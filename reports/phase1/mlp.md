# SYNAPSE experiment report

Sources: runs/p1_sequential_mlp, runs/p1_multitask_mlp

Generated from run directories; numbers are measured, not interpreted. With few seeds, overlapping intervals are not evidence of a difference.

## Sequential learning

Task sequence: transform/reverse → transform/caesar3 → transform/rotate2 → transform/swap_pairs

Metrics on the **test** split, exact match. ACC: final mean accuracy. Learning acc: accuracy right after learning each task. BWT: backward transfer (negative = forgetting). FWT: forward transfer vs. the untrained model. Forgetting: mean drop from best to final accuracy.

| method | metric | mean ± std | 95% CI | per seed |
|---|---|---|---|---|
| naive | acc | 0.251 ± 0.001 | [0.249, 0.252] | 0.251, 0.250, 0.251 |
| naive | learning_acc | 0.958 ± 0.005 | [0.947, 0.970] | 0.961, 0.953, 0.962 |
| naive | bwt | -0.944 ± 0.006 | [-0.958, -0.930] | -0.946, -0.937, -0.948 |
| naive | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| naive | forgetting | 0.944 ± 0.006 | [0.930, 0.958] | 0.946, 0.937, 0.948 |
| replay | acc | 0.479 ± 0.011 | [0.451, 0.506] | 0.490, 0.468, 0.477 |
| replay | learning_acc | 0.945 ± 0.010 | [0.921, 0.969] | 0.951, 0.934, 0.950 |
| replay | bwt | -0.622 ± 0.008 | [-0.642, -0.602] | -0.614, -0.621, -0.630 |
| replay | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| replay | forgetting | 0.622 ± 0.008 | [0.602, 0.642] | 0.614, 0.621, 0.630 |
| ewc | acc | 0.245 ± 0.001 | [0.242, 0.249] | 0.245, 0.244, 0.247 |
| ewc | learning_acc | 0.946 ± 0.009 | [0.922, 0.969] | 0.946, 0.936, 0.955 |
| ewc | bwt | -0.933 ± 0.011 | [-0.960, -0.907] | -0.935, -0.922, -0.943 |
| ewc | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| ewc | forgetting | 0.933 ± 0.011 | [0.907, 0.960] | 0.935, 0.922, 0.943 |
| joint | acc | 0.909 ± 0.017 | [0.868, 0.951] | 0.913, 0.891, 0.924 |
| joint | learning_acc | 0.899 ± 0.014 | [0.864, 0.935] | 0.900, 0.884, 0.913 |
| joint | bwt | 0.014 ± 0.004 | [0.003, 0.025] | 0.017, 0.009, 0.015 |
| joint | fwt | 0.000 ± 0.000 | [-0.001, 0.001] | 0.000, 0.001, 0.000 |
| joint | forgetting | 0.018 ± 0.012 | [-0.013, 0.049] | 0.020, 0.029, 0.005 |
| independent | acc | 0.960 ± 0.009 | [0.939, 0.981] | 0.965, 0.950, 0.965 |
| independent | learning_acc | 0.960 ± 0.009 | [0.939, 0.981] | 0.965, 0.950, 0.965 |
| independent | bwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| independent | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| independent | forgetting | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |

Seeds: [42, 123, 456]. Runs: 15.

![accuracy matrices](mlp_sequential_R.png)

![retention curves](mlp_sequential_curves.png)

Validation exact match during training (mean over seeds); dotted lines mark task switches. For `independent`, curves follow the model currently being trained; earlier tasks are kept by their own models, so their drop in this figure is not forgetting (see the accuracy matrix).

## Multitask generalisation

### p1_multitask_mlp

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/transform/reverse | 0.140 ± 0.004 | [0.130, 0.150] | 0.136, 0.140, 0.144 |
| test_length/transform/reverse | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/caesar3 | 0.812 ± 0.040 | [0.713, 0.911] | 0.778, 0.856, 0.802 |
| test_length/transform/caesar3 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/rotate1 | 0.727 ± 0.010 | [0.702, 0.752] | 0.726, 0.738, 0.718 |
| test_length/transform/rotate1 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/swap_pairs | 0.780 ± 0.021 | [0.728, 0.832] | 0.770, 0.804, 0.766 |
| test_length/transform/swap_pairs | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/sort | 0.774 ± 0.026 | [0.709, 0.839] | 0.770, 0.750, 0.802 |
| test_length/transform/sort | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/reverse.caesar3 | 0.142 ± 0.012 | [0.111, 0.173] | 0.156, 0.138, 0.132 |
| test_length/compose/reverse.caesar3 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/caesar3.rotate1 | 0.785 ± 0.005 | [0.773, 0.796] | 0.782, 0.782, 0.790 |
| test_length/compose/caesar3.rotate1 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/rotate1.swap_pairs | 0.608 ± 0.020 | [0.558, 0.658] | 0.626, 0.612, 0.586 |
| test_length/compose/rotate1.swap_pairs | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/swap_pairs.reverse | 0.151 ± 0.010 | [0.126, 0.175] | 0.162, 0.144, 0.146 |
| test_length/compose/swap_pairs.reverse | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/sequence/arith | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test_theta/sequence/arith | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/sequence/geom | 0.047 ± 0.029 | [-0.026, 0.120] | 0.014, 0.070, 0.056 |
| test_theta/sequence/geom | 0.072 ± 0.019 | [0.024, 0.120] | 0.083, 0.083, 0.050 |
| test/sequence/fib | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/induction/shift | 0.081 ± 0.009 | [0.058, 0.103] | 0.080, 0.072, 0.090 |
| test_theta/induction/shift | 0.030 ± 0.011 | [0.002, 0.058] | 0.042, 0.020, 0.028 |
| test/induction/lookup | 0.315 ± 0.034 | [0.230, 0.399] | 0.316, 0.280, 0.348 |
| test/compose/rotate1.reverse | 0.007 ± 0.001 | [0.004, 0.010] | 0.006, 0.008, 0.008 |
| test/compose/caesar3.swap_pairs | 0.012 ± 0.003 | [0.003, 0.021] | 0.010, 0.010, 0.016 |
