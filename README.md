# FlashInfer PCIe IPC all-reduce microbenchmark

Companion script for the vLLM RFC on auto-enabling `FLASHINFER_PCIE_IPC` (vllm-project/vllm#71638, branch `pcie-ipc-auto-mode`).
Run one process per GPU on a single-node host with full CUDA peer access over PCIe and no NVLink:

```bash
torchrun --nproc_per_node=<TP> bench_allreduce.py --hidden 2048 4096 8192 \
  --ws-caps 8388608 1048576 65536 --tune-cache-dir <dir> --output-json tp<TP>.json
```

Before building any communicator, the script runs vLLM's functional P2P check (CUDA IPC write/readback, `can_actually_p2p`, for every GPU pair) and prints `P2P preflight: N/N cross-GPU directions passed`.
If any direction fails it names them and exits with status 2 instead of stalling in an NCCL or IPC warmup: the driver (`nvidia-smi topo -p2p r`) can report P2P on platforms that drop peer writes, and vLLM's default `VLLM_SKIP_P2P_CHECK=1` trusts the driver (see vllm-project/vllm#51513).
In auto mode the PCIe IPC backend always runs this check, so such hosts fall back to another all-reduce backend.

Please post the JSON (or the preflight output if it fails) with your GPU model, PCIe generation and driver version on the RFC issue.
