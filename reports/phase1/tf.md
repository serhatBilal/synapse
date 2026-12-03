# SYNAPSE experiment report

Sources: runs/p1_sequential_tf, runs/p1_multitask_tf

Generated from run directories; numbers are measured, not interpreted. With few seeds, overlapping intervals are not evidence of a difference.

## Sequential learning

Task sequence: transform/reverse → transform/caesar3 → transform/rotate2 → transform/swap_pairs

Metrics on the **test** split, exact match. ACC: final mean accuracy. Learning acc: accuracy right after learning each task. BWT: backward transfer (negative = forgetting). FWT: forward transfer vs. the untrained model. Forgetting: mean drop from best to final accuracy.

| method | metric | mean ± std | 95% CI | per seed |
|---|---|---|---|---|
| naive | acc | 0.249 ± 0.001 | [0.246, 0.252] | 0.251, 0.249, 0.248 |
| naive | learning_acc | 0.994 ± 0.001 | [0.992, 0.995] | 0.994, 0.993, 0.995 |
| naive | bwt | -0.993 ± 0.002 | [-0.999, -0.987] | -0.991, -0.993, -0.995 |
| naive | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| naive | forgetting | 0.993 ± 0.002 | [0.987, 0.999] | 0.991, 0.993, 0.995 |
| replay | acc | 0.918 ± 0.096 | [0.681, 1.156] | 0.809, 0.988, 0.958 |
| replay | learning_acc | 0.923 ± 0.101 | [0.673, 1.172] | 0.808, 0.998, 0.962 |
| replay | bwt | -0.006 ± 0.008 | [-0.025, 0.014] | 0.001, -0.014, -0.004 |
| replay | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| replay | forgetting | 0.008 ± 0.006 | [-0.007, 0.024] | 0.003, 0.015, 0.007 |
| ewc | acc | 0.248 ± 0.001 | [0.247, 0.250] | 0.249, 0.248, 0.248 |
| ewc | learning_acc | 0.992 ± 0.003 | [0.985, 0.999] | 0.990, 0.995, 0.992 |
| ewc | bwt | -0.992 ± 0.004 | [-1.003, -0.981] | -0.987, -0.996, -0.992 |
| ewc | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| ewc | forgetting | 0.992 ± 0.004 | [0.981, 1.003] | 0.987, 0.996, 0.992 |
| joint | acc | 0.997 ± 0.002 | [0.991, 1.002] | 0.994, 0.996, 0.999 |
| joint | learning_acc | 0.994 ± 0.002 | [0.990, 0.998] | 0.996, 0.994, 0.992 |
| joint | bwt | 0.003 ± 0.005 | [-0.009, 0.016] | -0.001, 0.003, 0.009 |
| joint | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| joint | forgetting | -0.001 ± 0.006 | [-0.016, 0.014] | 0.005, -0.001, -0.007 |
| independent | acc | 0.997 ± 0.002 | [0.992, 1.002] | 0.994, 0.998, 0.998 |
| independent | learning_acc | 0.997 ± 0.002 | [0.992, 1.002] | 0.994, 0.998, 0.998 |
| independent | bwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| independent | fwt | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| independent | forgetting | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |

Seeds: [42, 123, 456]. Runs: 15.

![accuracy matrices](tf_sequential_R.png)

![retention curves](tf_sequential_curves.png)

Validation exact match during training (mean over seeds); dotted lines mark task switches. For `independent`, curves follow the model currently being trained; earlier tasks are kept by their own models, so their drop in this figure is not forgetting (see the accuracy matrix).

## Multitask generalisation

### p1_multitask_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/transform/reverse | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/transform/reverse | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/caesar3 | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/transform/caesar3 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/rotate1 | 0.999 ± 0.001 | [0.996, 1.002] | 1.000, 0.998, 1.000 |
| test_length/transform/rotate1 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/swap_pairs | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/transform/swap_pairs | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/sort | 0.999 ± 0.001 | [0.996, 1.002] | 0.998, 0.998, 1.000 |
| test_length/transform/sort | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/reverse.caesar3 | 0.999 ± 0.001 | [0.996, 1.002] | 1.000, 0.998, 1.000 |
| test_length/compose/reverse.caesar3 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/caesar3.rotate1 | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/compose/caesar3.rotate1 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/rotate1.swap_pairs | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/compose/rotate1.swap_pairs | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/swap_pairs.reverse | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/compose/swap_pairs.reverse | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/sequence/arith | 0.004 ± 0.007 | [-0.013, 0.020] | 0.011, 0.000, 0.000 |
| test_theta/sequence/arith | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/sequence/geom | 0.991 ± 0.016 | [0.950, 1.031] | 1.000, 0.972, 1.000 |
| test_theta/sequence/geom | 0.978 ± 0.019 | [0.930, 1.026] | 1.000, 0.967, 0.967 |
| test/sequence/fib | 0.032 ± 0.027 | [-0.037, 0.100] | 0.048, 0.000, 0.048 |
| test/induction/shift | 0.111 ± 0.002 | [0.106, 0.117] | 0.110, 0.114, 0.110 |
| test_theta/induction/shift | 0.001 ± 0.001 | [-0.002, 0.004] | 0.000, 0.002, 0.002 |
| test/induction/lookup | 0.617 ± 0.281 | [-0.082, 1.315] | 0.368, 0.922, 0.560 |
| test/compose/rotate1.reverse | 0.008 ± 0.011 | [-0.018, 0.034] | 0.000, 0.004, 0.020 |
| test/compose/caesar3.swap_pairs | 0.001 ± 0.001 | [-0.002, 0.004] | 0.000, 0.002, 0.002 |
