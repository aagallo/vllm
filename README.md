# FlashInfer PCIe IPC all-reduce microbenchmark

Companion script for the vLLM RFC on auto-enabling `FLASHINFER_PCIE_IPC` (branch `pcie-ipc-auto-enable-v2`).
Run one process per GPU on a single-node host with full CUDA peer access over PCIe and no NVLink:

```bash
torchrun --nproc_per_node=<TP> bench_allreduce.py --hidden 2048 4096 8192 \
  --ws-caps 8388608 1048576 65536 --tune-cache-dir <dir> --output-json tp<TP>.json
```

Please post the JSON with your GPU model, PCIe generation and driver version on the RFC issue.
