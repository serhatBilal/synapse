# Experiments

Each entry separates **observations** (measured numbers, with run ids) from **interpretation**.
No research experiments have been run yet.

## ENV-001 — Hardware and numeric-precision characterisation (2026-12-03)

Setup: GTX 1650 Mobile (TU117), torch 2.15.0+cu132, dense square matmul, warm-up then timed.

Observations:

| dtype | TFLOPS (n=1024) | TFLOPS (n=4096) |
|---|---|---|
| fp32 | 1.98 | 1.76 |
| bf16 | 1.87 | 1.68 |
| fp16 | 0.35–0.42 | 0.42 |

On CPU (i7-9750H), bf16 matmul (512³) took 0.189 s against 0.001 s for fp32.
A seeded 4-layer Transformer forward/backward was bit-identical across two runs with
deterministic algorithms enabled.

Interpretation: TU117 has no tensor cores, and this cuBLAS build does not run fp16 GEMM
efficiently on it. Mixed-precision fp16 would slow training down, so fp32 is the default. Re-run
`synapse env-check` after any driver or PyTorch change.

## SMOKE — Infrastructure verification

`configs/exp/smoke.yaml` is a teacher-student regression used to verify the pipeline, not a
research result. Its summary reports a predict-zero baseline next to the model.
