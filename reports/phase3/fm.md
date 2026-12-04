# SYNAPSE experiment report

Sources: runs/p3_probe/20261204T065547915728Z-d3815748, runs/p3_adapt/20261204T071453993531Z-3e3e6367

Generated from run directories; numbers are measured, not interpreted. With few seeds, overlapping intervals are not evidence of a difference.




## Foundation-model selection probe (Phase 3)

Memory is peak allocated by PyTorch (MiB). Exact match: 3-shot, val split, base model, mean over tasks.

| model/precision | loaded | eval peak | long-prompt peak | LoRA train peak | s/step | gen tok/s | mean EM | agree w/ fp32 |
|---|---|---|---|---|---|---|---|---|
| smollm2-135m/fp32 | 520.9 | 686.5 | 821.2 | 668.2 | 0.628 | 155.7 | 0.052 |  |
| smollm2-135m/fp16 | 256.6 | 358.1 | 424.0 | 357.9 | 1.761 | 61.8 | 0.052 | 0.968 |
| smollm2-360m/fp32 | 1384.8 | 1640.2 | 1888.8 | 1613.1 | 1.683 | 81.7 | 0.087 |  |
| smollm2-360m/fp16 | 704.1 | 854.7 | 968.4 | 851.7 | 4.931 | 27.0 | 0.090 | 0.975 |
| qwen2.5-0.5b/fp32 | 1885.3 | 2087.2 | 2271.4 | 2117.9 | 1.775 | 62.5 | 0.095 |  |
| qwen2.5-0.5b/fp16 | 950.2 | 1074.2 | 1143.3 | 1101.7 | 5.473 | 20.8 | 0.092 | 0.980 |
| qwen3-0.6b/fp32 | OutOfMemoryError | | | | | | | |
| qwen3-0.6b/fp16 | 1136.9 | 1434.1 | 1701.0 | 1313.8 | 6.673 | 17.1 | 0.128 |  |

## Foundation model: base vs LoRA-adapted (Phase 3)

### p3_adapt

Model `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf` (fp32), seeds 42, 123, 456.

| seed | adapter params | steps | loss first → last | train peak MiB | base unchanged | adapter-off = base |
|---|---|---|---|---|---|---|
| 42 | 4399104 | 300 | 1.788 → 0.774 | 2177 | True | True (256 prompts) |
| 123 | 4399104 | 300 | 1.417 → 0.460 | 2177 | True | True (256 prompts) |
| 456 | 4399104 | 300 | 1.141 → 0.674 | 2176 | True | True (256 prompts) |

Mean exact match over task groups (each seed averages its tasks first):

| group | tasks | base | adapted | delta | delta per seed |
|---|---|---|---|---|---|
| trained tasks, test | 14 | 0.082 ± 0.006 | 0.444 ± 0.013 | 0.362 ± 0.009 [0.340, 0.383] | 0.366, 0.352, 0.368 |
| trained tasks, test_length | 9 | 0.026 ± 0.002 | 0.155 ± 0.020 | 0.129 ± 0.022 [0.075, 0.184] | 0.104, 0.138, 0.146 |
| trained tasks, test_theta | 3 | 0.023 ± 0.007 | 0.282 ± 0.031 | 0.258 ± 0.038 [0.165, 0.352] | 0.261, 0.219, 0.294 |
| trained tasks, val | 14 | 0.079 ± 0.003 | 0.444 ± 0.009 | 0.366 ± 0.011 [0.338, 0.394] | 0.367, 0.354, 0.376 |
| untrained tasks, test | 2 | 0.005 ± 0.000 | 0.003 ± 0.003 | -0.002 ± 0.003 [-0.009, 0.006] | -0.005, 0.000, 0.000 |
| untrained tasks, test_length | 2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 [0.000, 0.000] | 0.000, 0.000, 0.000 |
| untrained tasks, val | 2 | 0.003 ± 0.003 | 0.005 ± 0.009 | 0.002 ± 0.012 [-0.027, 0.030] | -0.005, -0.005, 0.015 |

Per split/task (mean over seeds; parse rate = share of answers in the expected format):

| split/task | trained | base | adapted | delta per seed | base parse | adapted parse |
|---|---|---|---|---|---|---|
| val/transform/reverse | yes | 0.130 | 0.957 | +0.86, +0.79, +0.83 | 1.00 | 1.00 |
| test/transform/reverse | yes | 0.140 | 0.940 | +0.77, +0.80, +0.83 | 1.00 | 1.00 |
| test_length/transform/reverse | yes | 0.003 | 0.213 | +0.22, +0.21, +0.20 | 1.00 | 1.00 |
| val/transform/caesar3 | yes | 0.000 | 0.933 | +0.88, +0.99, +0.93 | 1.00 | 1.00 |
| test/transform/caesar3 | yes | 0.000 | 0.927 | +0.87, +0.98, +0.93 | 1.00 | 1.00 |
| test_length/transform/caesar3 | yes | 0.000 | 0.183 | +0.16, +0.18, +0.21 | 1.00 | 1.00 |
| val/transform/rotate1 | yes | 0.313 | 0.997 | +0.67, +0.66, +0.72 | 1.00 | 1.00 |
| test/transform/rotate1 | yes | 0.363 | 0.987 | +0.62, +0.60, +0.65 | 1.00 | 1.00 |
| test_length/transform/rotate1 | yes | 0.227 | 0.827 | +0.40, +0.69, +0.71 | 1.00 | 1.00 |
| val/transform/swap_pairs | yes | 0.030 | 0.603 | +0.76, +0.41, +0.55 | 1.00 | 1.00 |
| test/transform/swap_pairs | yes | 0.013 | 0.597 | +0.63, +0.51, +0.61 | 1.00 | 1.00 |
| test_length/transform/swap_pairs | yes | 0.000 | 0.023 | +0.05, +0.01, +0.01 | 1.00 | 1.00 |
| val/transform/sort | yes | 0.027 | 0.543 | +0.42, +0.56, +0.57 | 1.00 | 1.00 |
| test/transform/sort | yes | 0.023 | 0.530 | +0.51, +0.44, +0.57 | 1.00 | 1.00 |
| test_length/transform/sort | yes | 0.000 | 0.107 | +0.04, +0.14, +0.14 | 1.00 | 1.00 |
| val/compose/reverse.caesar3 | yes | 0.000 | 0.000 | +0.00, +0.00, +0.00 | 1.00 | 1.00 |
| test/compose/reverse.caesar3 | yes | 0.000 | 0.007 | +0.00, +0.01, +0.01 | 1.00 | 1.00 |
| test_length/compose/reverse.caesar3 | yes | 0.000 | 0.000 | +0.00, +0.00, +0.00 | 1.00 | 1.00 |
| val/compose/caesar3.rotate1 | yes | 0.000 | 0.057 | +0.06, +0.06, +0.05 | 1.00 | 1.00 |
| test/compose/caesar3.rotate1 | yes | 0.000 | 0.070 | +0.07, +0.08, +0.06 | 1.00 | 1.00 |
| test_length/compose/caesar3.rotate1 | yes | 0.000 | 0.003 | +0.01, +0.00, +0.00 | 1.00 | 1.00 |
| val/compose/rotate1.swap_pairs | yes | 0.047 | 0.617 | +0.68, +0.45, +0.58 | 1.00 | 1.00 |
| test/compose/rotate1.swap_pairs | yes | 0.043 | 0.603 | +0.66, +0.50, +0.52 | 1.00 | 1.00 |
| test_length/compose/rotate1.swap_pairs | yes | 0.000 | 0.033 | +0.06, +0.01, +0.03 | 1.00 | 1.00 |
| val/compose/swap_pairs.reverse | yes | 0.030 | 0.137 | +0.08, +0.22, +0.02 | 0.99 | 1.00 |
| test/compose/swap_pairs.reverse | yes | 0.027 | 0.110 | +0.04, +0.18, +0.03 | 1.00 | 1.00 |
| test_length/compose/swap_pairs.reverse | yes | 0.000 | 0.003 | +0.00, +0.00, +0.01 | 1.00 | 1.00 |
| val/sequence/arith | yes | 0.012 | 0.190 | +0.13, +0.18, +0.23 | 0.96 | 0.96 |
| test/sequence/arith | yes | 0.019 | 0.216 | +0.16, +0.20, +0.23 | 0.96 | 0.98 |
| test_theta/sequence/arith | yes | 0.005 | 0.290 | +0.37, +0.16, +0.32 | 0.95 | 0.95 |
| val/sequence/geom | yes | 0.004 | 0.051 | +0.05, +0.04, +0.05 | 0.99 | 1.00 |
| test/sequence/geom | yes | 0.009 | 0.113 | +0.10, +0.11, +0.10 | 1.00 | 1.00 |
| test_theta/sequence/geom | yes | 0.011 | 0.478 | +0.43, +0.47, +0.50 | 1.00 | 1.00 |
| val/sequence/fib | yes | 0.000 | 0.054 | +0.08, +0.00, +0.08 | 0.97 | 0.99 |
| test/sequence/fib | yes | 0.000 | 0.056 | +0.11, +0.00, +0.06 | 0.98 | 0.98 |
| val/induction/shift | yes | 0.103 | 0.097 | -0.04, +0.01, +0.01 | 1.00 | 1.00 |
| test/induction/shift | yes | 0.073 | 0.090 | +0.02, +0.00, +0.03 | 1.00 | 1.00 |
| test_theta/induction/shift | yes | 0.053 | 0.077 | -0.02, +0.03, +0.06 | 1.00 | 1.00 |
| val/induction/lookup | yes | 0.403 | 0.987 | +0.51, +0.59, +0.65 | 1.00 | 1.00 |
| test/induction/lookup | yes | 0.443 | 0.977 | +0.57, +0.51, +0.52 | 1.00 | 1.00 |
| val/compose/rotate1.reverse | no | 0.007 | 0.010 | -0.01, -0.01, +0.03 | 1.00 | 1.00 |
| test/compose/rotate1.reverse | no | 0.010 | 0.007 | -0.01, +0.00, +0.00 | 1.00 | 1.00 |
| test_length/compose/rotate1.reverse | no | 0.000 | 0.000 | +0.00, +0.00, +0.00 | 1.00 | 1.00 |
| val/compose/caesar3.swap_pairs | no | 0.000 | 0.000 | +0.00, +0.00, +0.00 | 1.00 | 1.00 |
| test/compose/caesar3.swap_pairs | no | 0.000 | 0.000 | +0.00, +0.00, +0.00 | 1.00 | 1.00 |
| test_length/compose/caesar3.swap_pairs | no | 0.000 | 0.000 | +0.00, +0.00, +0.00 | 1.00 | 1.00 |
