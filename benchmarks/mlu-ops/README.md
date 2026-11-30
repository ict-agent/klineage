# MLU operator benchmark

opbench.py generates 118 BANG C operators (elementwise, scalar, fused,
broadcast, reduction, GEMM, memory), builds a KLineage Problem for each with
the torch implementation as reference, and evaluates them on the device with
klineage.evaluate. It then adds steady-state (back-to-back) timings through
torch_mlu's JIT loader, because the harness policy syncs after every call.

    KLINEAGE_MLU_TESTS=1 python3 opbench.py              # all ops, resumable
    python3 opbench.py --only silu,softmax               # subset
    python3 opbench.py --check-only                      # cncc only
    python3 direct.py softmax matmul_fp32_outer_128x256x256   # raw errors + timings

SUMMARY.md and summary.csv hold the MLU370 results (torch 2.5.0, torch_mlu
1.24.1, cncc 4.15). Rerun to reproduce on another SoC.