#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""All-reduce microbenchmark: FLASHINFER_PCIE_IPC vs CUSTOM vs PYNCCL (+ NCCL symm).

Phase-2 harness for the PCIe IPC auto-enable RFC. Modelled on vLLM's
benchmarks/kernels/benchmark_device_communicators.py (same CUDA-graph timing
scheme: N all-reduces captured in one graph, graph replayed), with three
changes that matter for this question:

* the FlashInfer PCIe IPC backend is included (forced on, set up with the
  exact batch buckets, tuned once into --tune-cache-dir);
* several hidden sizes and decode-sized batches, not one fixed 8192 hidden;
* every graph replay is timed with CUDA events, so median and p99 per op are
  reported, not only the mean.

Before any communicator is built it runs vLLM's functional P2P check (CUDA
IPC write/readback for every GPU pair) and exits with status 2, naming the
failed directions, if peer writes do not arrive.

It also records what the *auto* gate decides on this host (PCIe IPC auto
decision, CustomAllreduce enabled or not), so the topology and the latency
table end up in the same JSON.

Run (one process per GPU, single node):
    torchrun --nproc_per_node=4 bench_allreduce.py --output-json tp4.json
    NCCL symm-mem column: add --with-nccl-symm and export
    VLLM_USE_NCCL_SYMM_MEM=1 NCCL_CUMEM_ENABLE=1 (no NVLS on PCIe hosts).

Only rank 0 prints and writes. Every rank runs the same sequence of
collectives; a backend that rejects a shape rejects it on every rank.
"""

import argparse
import json
import os
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

DTYPE = torch.bfloat16
DEFAULT_HIDDEN = [4096, 8192, 2048]  # Qwen3-8B, RFC table, Qwen3-30B-A3B
DEFAULT_BATCHES = [2**i for i in range(12)]  # 1..2048
OPS_PER_GRAPH = 10


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    k = min(len(s) - 1, max(0, round(q / 100.0 * (len(s) - 1))))
    return s[k]


def time_backend(fn, inp, ctx, warmup: int, trials: int, use_graph: bool):
    """Return per-op latencies (us) for `fn(inp)`; one sample per replay."""
    stream = torch.cuda.Stream()
    torch.accelerator.synchronize()
    with torch.cuda.stream(stream), ctx:
        x = inp.clone()
        for _ in range(3):  # eager warmup on the capture stream
            fn(x)
        if use_graph:
            graph = torch.cuda.CUDAGraph()
            # NCCL symm-mem ops need vLLM's graph pool id (set by graph_capture
            # in vLLM); give every capture its own pool and register it.
            pool = torch.cuda.graph_pool_handle()
            from vllm.distributed.device_communicators.pynccl_allocator import (
                set_graph_pool_id,
            )

            set_graph_pool_id(pool)
            with torch.cuda.graph(graph, stream=stream, pool=pool):
                for _ in range(OPS_PER_GRAPH):
                    out = fn(x)
    torch.accelerator.synchronize()

    def step():
        if use_graph:
            graph.replay()
        else:
            for _ in range(OPS_PER_GRAPH):
                fn(x)

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            step()
        torch.accelerator.synchronize()
        samples = []
        for _ in range(trials):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            step()
            end.record(stream)
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000.0 / OPS_PER_GRAPH)
    if not use_graph:
        out = fn(x)
    return samples, out


def p2p_preflight(rank: int, world: int, cpu_group) -> dict:
    """Run vLLM's functional P2P check (the CUDA IPC write/readback behind
    gpu_p2p_access_check) for every ordered pair of the local GPUs before any
    communicator exists, and exit non-zero naming the failed directions.

    Drivers can report P2P (``nvidia-smi topo -p2p``) on platforms that drop
    peer writes, where NCCL and IPC all-reduce warmups stall instead of
    failing. The verdict also seeds vLLM's in-process P2P cache, so the auto
    gate below sees the same result without a second test.
    """
    from vllm.distributed.device_communicators import all_reduce_utils

    verdict = [None]
    if rank == 0:
        pairs = [(i, j) for i in range(world) for j in range(world)]
        start = time.perf_counter()
        ok = all_reduce_utils.can_actually_p2p(*zip(*pairs))
        verdict = [
            {
                "cache": {f"{i}->{j}": bool(r) for (i, j), r in zip(pairs, ok)},
                "seconds": round(time.perf_counter() - start, 2),
            }
        ]
    dist.broadcast_object_list(verdict, src=0, group=cpu_group)
    cache = verdict[0]["cache"]
    cross = [k for k in cache if len(set(k.split("->"))) == 2]
    failed = [k for k in cross if not cache[k]]
    if rank == 0:
        print(
            f"P2P preflight: {len(cross) - len(failed)}/{len(cross)} cross-GPU "
            f"directions passed CUDA IPC write/readback in "
            f"{verdict[0]['seconds']} s",
            flush=True,
        )
    if failed:
        if rank == 0:
            print(
                "P2P preflight FAILED for " + ", ".join(failed) + ": CUDA IPC "
                "write/readback between these GPUs fails, so NCCL and IPC "
                "all-reduces may stall or corrupt results. Drivers can report "
                "P2P (nvidia-smi topo -p2p r) even then, and vLLM's default "
                "VLLM_SKIP_P2P_CHECK=1 trusts the driver (see "
                "vllm-project/vllm#51513). Select GPUs with working P2P via "
                "CUDA_VISIBLE_DEVICES or fix the platform (often PCIe ACS with "
                "the IOMMU in translated mode: BIOS ACS off or iommu=pt).",
                flush=True,
            )
        dist.destroy_process_group()
        raise SystemExit(2)
    all_reduce_utils._gpu_p2p_access_cache = cache
    return verdict[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hidden", type=int, nargs="+", default=DEFAULT_HIDDEN)
    p.add_argument("--batches", type=int, nargs="+", default=DEFAULT_BATCHES)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--eager", action="store_true", help="no CUDA graphs")
    p.add_argument("--with-nccl-symm", action="store_true")
    p.add_argument("--min-bytes", type=int, default=4 * 1024)
    p.add_argument("--max-bytes", type=int, default=8 * 1024 * 1024)
    p.add_argument("--ws-caps", type=int, nargs="*", help="PCIe IPC workspace caps (bytes)")
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--skip-pcie-ipc", action="store_true")
    p.add_argument("--tune-cache-dir", default="/tmp/pcie_ipc_bench_tune")
    p.add_argument("--output-json")
    args = p.parse_args()

    # Keep CustomAllreduce max sizes independent of torch symm-mem.
    os.environ.setdefault("VLLM_ALLREDUCE_USE_SYMM_MEM", "0")

    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    cpu_group = dist.new_group(backend="gloo")
    preflight = p2p_preflight(rank, world, cpu_group)
    nccl_group = dist.new_group(backend="nccl")

    from vllm.distributed.device_communicators import (
        flashinfer_pcie_ipc_all_reduce as pcie_ipc,
    )
    from vllm.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )
    from vllm.distributed.device_communicators.pynccl import (
        PyNcclCommunicator,
        register_nccl_symmetric_ops,
    )

    max_bytes = args.max_bytes
    pynccl = PyNcclCommunicator(group=cpu_group, device=device)
    if args.with_nccl_symm:
        register_nccl_symmetric_ops(pynccl)
    ca = CustomAllreduce(group=cpu_group, device=device, max_size=max_bytes + 1)

    # What would auto mode do on this host? Runs only the collective gate checks;
    # nothing is allocated until setup(), which this instance never calls.
    auto = pcie_ipc.FlashInferPcieIpcAllReduce(
        group=nccl_group, tune_group=cpu_group, device=device, force=False
    )
    topo = {
        "world_size": world,
        "gpu": torch.cuda.get_device_name(device),
        "capability": ".".join(map(str, torch.cuda.get_device_capability(device))),
        "flashinfer_pcie_ipc_available": pcie_ipc._pcie_ipc_available,
        "p2p_preflight": preflight,
        "pcie_ipc_auto_enabled": not auto.disabled,
        "custom_allreduce_enabled": not ca.disabled,
        "can_access_peer": [
            torch.cuda.can_device_access_peer(local_rank, j)
            for j in range(torch.cuda.device_count())
            if j != local_rank
        ],
    }

    results: dict = {"topology": topo, "args": vars(args), "results": []}
    if rank == 0:
        print(json.dumps(topo, indent=1), flush=True)
    caps = sorted(set(args.ws_caps or [args.max_bytes]), reverse=True)

    def measure(row, name, fn, ctx, env, inp, ref):
        saved = {k: os.environ.get(k) for k in (env or {})}
        os.environ.update(env or {})
        try:
            samples, out = time_backend(
                fn, inp, ctx, args.warmup, args.trials, not args.eager
            )
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        row[name] = {
            "median_us": round(statistics.median(samples), 2),
            "p99_us": round(percentile(samples, 99), 2),
            "mean_us": round(statistics.fmean(samples), 2),
            "max_abs_err_vs_nccl": (out.float() - ref.float()).abs().max().item(),
        }

    def sample(batch, hidden):
        torch.manual_seed(1234 + rank)
        inp = torch.randn(batch, hidden, dtype=DTYPE, device=device)
        ref = inp.clone()
        dist.all_reduce(ref, group=nccl_group)
        return inp, ref

    def save():
        if rank == 0 and args.output_json:
            Path(args.output_json).write_text(json.dumps(results, indent=1))

    for hidden in args.hidden:
        hb = [
            b for b in args.batches
            if args.min_bytes <= b * hidden * DTYPE.itemsize <= args.max_bytes
        ]
        rows = {}
        # Baselines (what dispatch falls through to), every size.
        if not args.skip_baselines:
            backends = [("pynccl", lambda t: pynccl.all_reduce(t), nullcontext, None)]
            if not ca.disabled:
                for algo in ("1stage", "2stage"):
                    backends.append((f"custom_{algo}", lambda t: ca.custom_all_reduce(t),
                                     ca.capture, {"VLLM_CUSTOM_ALLREDUCE_ALGO": algo}))
            for batch in hb:
                inp, ref = sample(batch, hidden)
                row = rows.setdefault(batch, {"hidden": hidden, "batch": batch,
                                              "bytes": inp.numel() * DTYPE.itemsize})
                for name, fn, ctx_factory, env in backends:
                    if name.startswith("custom") and not ca.should_custom_ar(inp):
                        continue
                    measure(row, name, fn, ctx_factory(), env, inp, ref)
                dist.barrier(group=cpu_group)
                if rank == 0:
                    print(f"[progress] base h{hidden} b{batch} done", flush=True)
        # PCIe IPC (forced), once per workspace cap: the workspace and the tuned
        # set are sized to the sizes <= cap, as a size-capped auto mode would.
        for cap in caps:
            if args.skip_pcie_ipc or not pcie_ipc._pcie_ipc_available:
                break
            cb = [b for b in hb if b * hidden * DTYPE.itemsize <= cap]
            if not cb:
                continue
            key = "flashinfer_pcie_ipc" if cap == caps[0] else f"pcie_ipc_ws{cap // 1024}k"
            try:
                pcie = pcie_ipc.FlashInferPcieIpcAllReduce(
                    group=nccl_group, tune_group=cpu_group, device=device, force=True
                )
            except ValueError as e:  # no full peer access
                if rank == 0:
                    print(f"[pcie_ipc] not measurable: {e}", flush=True)
                break
            cache = Path(args.tune_cache_dir) / f"tp{world}_h{hidden}_cap{cap}.json"
            cache.parent.mkdir(parents=True, exist_ok=True)
            if rank == 0:
                print(f"[progress] PCIe IPC setup+tune h{hidden} cap{cap} "
                      f"batches={cb} ...", flush=True)
            t0 = time.perf_counter()
            pcie.setup(hidden_dim=hidden, dtype=DTYPE, capture_sizes=cb,
                       tune_cache=cache)
            results.setdefault("pcie_ipc_setup_s", {})[f"{key}:{hidden}"] = {
                "s": round(time.perf_counter() - t0, 2), "cap_bytes": cap,
                "tuned_batches": cb}
            if rank == 0:
                print(f"[progress] setup h{hidden} cap{cap} took "
                      f"{time.perf_counter() - t0:.1f}s", flush=True)
            for batch in cb:
                inp, ref = sample(batch, hidden)
                row = rows.setdefault(batch, {"hidden": hidden, "batch": batch,
                                              "bytes": inp.numel() * DTYPE.itemsize})
                if pcie.should_use(inp):
                    measure(row, key, lambda t, c=pcie: c.all_reduce(t),
                            pcie.capture(), None, inp, ref)
                dist.barrier(group=cpu_group)
                if rank == 0:
                    print(f"[progress] {key} h{hidden} b{batch} done", flush=True)
            pcie.destroy()
            dist.barrier(group=cpu_group)
        results["results"].extend(rows[b] for b in sorted(rows))
        save()
        if rank == 0:
            print(f"[progress] hidden {hidden} done", flush=True)

    if rank == 0:
        print(json.dumps(topo, indent=1), flush=True)
        names = sorted(
            {k for r in results["results"] for k in r if isinstance(r[k], dict)}
        )
        print(
            f"\nmedian / p99 per op, us (TP{world}, bf16, "
            f"{'eager' if args.eager else 'CUDA graph'})"
        )
        print(
            f"{'hidden':>6} {'batch':>5} {'KiB':>6} "
            + " ".join(f"{n:>22}" for n in names)
        )
        for r in results["results"]:
            cells = []
            for n in names:
                v = r.get(n)
                cells.append(
                    f"{v['median_us']:>10.1f} / {v['p99_us']:<9.1f}"
                    if v
                    else f"{'-':>22}"
                )
            print(
                f"{r['hidden']:>6} {r['batch']:>5} {r['bytes'] // 1024:>6} "
                + " ".join(cells)
            )
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(results, indent=1))
    ca.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
