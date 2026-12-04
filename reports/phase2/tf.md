# SYNAPSE experiment report

Sources: runs/p2_collect_tf/20261204T042250964710Z-fb776739

Generated from run directories; numbers are measured, not interpreted. With few seeds, overlapping intervals are not evidence of a difference.



## Experience collection (Phase 2)

### p2_collect_tf

Seeds: 42, 123, 456. Model: `p1_multitask_tf/transformer`.

| store table | rows per seed |
|---|---|
| experiences | 16225, 16225, 16225 |
| statements | 62, 62, 62 |
| skills | 45, 45, 45 |
| skill_events | 45, 45, 45 |
| edges | 56220, 56220, 56220 |

Model exact match from verified experiences (greedy decoding; checked equal to the teacher-forced evaluator on the same examples):

| split/task | mean ± std | 95% CI | per seed |
|---|---|---|---|
| test/transform/reverse | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/transform/reverse | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/caesar3 | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/transform/caesar3 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/rotate1 | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/transform/rotate1 | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/swap_pairs | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_length/transform/swap_pairs | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/transform/sort | 0.998 ± 0.003 | [0.991, 1.006] | 1.000, 0.995, 1.000 |
| test_length/transform/sort | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/reverse.caesar3 | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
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
| test/induction/shift | 0.103 ± 0.016 | [0.063, 0.143] | 0.115, 0.085, 0.110 |
| test_theta/induction/shift | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/induction/lookup | 0.635 ± 0.273 | [-0.044, 1.314] | 0.390, 0.930, 0.585 |
| test/compose/rotate1.reverse | 0.010 ± 0.010 | [-0.015, 0.035] | 0.000, 0.010, 0.020 |
| test_length/compose/rotate1.reverse | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |
| test/compose/caesar3.swap_pairs | 0.002 ± 0.003 | [-0.006, 0.009] | 0.005, 0.000, 0.000 |
| test_length/compose/caesar3.swap_pairs | 0.000 ± 0.000 | [0.000, 0.000] | 0.000, 0.000, 0.000 |

Skills induced from train-split experiences, validated on val; test and test_length are reported only. Status per seed:

| task | candidate | status | val | test | test_length acc. | note |
|---|---|---|---|---|---|---|
| transform/reverse | reverse | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| transform/caesar3 | caesar3 | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| transform/rotate1 | rotate1 | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| transform/swap_pairs | swap_pairs | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| transform/sort | sort | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| compose/reverse.caesar3 | caesar3 then reverse | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| compose/reverse.caesar3 | reverse then caesar3 | rejected, rejected, rejected | 200/200, 200/200, 200/200 | -, -, - | -, -, - | redundant: equivalent to the approved candidate |
| compose/caesar3.rotate1 | caesar3 then rotate1 | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| compose/caesar3.rotate1 | rotate1 then caesar3 | rejected, rejected, rejected | 200/200, 200/200, 200/200 | -, -, - | -, -, - | redundant: equivalent to the approved candidate |
| compose/rotate1.swap_pairs | swap_pairs then rotate1 | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| compose/swap_pairs.reverse | reverse then swap_pairs | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| compose/rotate1.reverse | reverse then rotate1 | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| compose/rotate1.reverse | rotate_right1 then reverse | rejected, rejected, rejected | 200/200, 200/200, 200/200 | -, -, - | -, -, - | redundant: equivalent to the approved candidate |
| compose/caesar3.swap_pairs | caesar3 then swap_pairs | approved, approved, approved | 200/200, 200/200, 200/200 | 500/500, 500/500, 500/500 | 1.00, 1.00, 1.00 |  |
| compose/caesar3.swap_pairs | swap_pairs then caesar3 | rejected, rejected, rejected | 200/200, 200/200, 200/200 | -, -, - | -, -, - | redundant: equivalent to the approved candidate |
