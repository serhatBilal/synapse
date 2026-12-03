# SYNAPSE experiment report

Sources: runs/p1_single_arith_s2000_tf, runs/p1_single_arith_s571_tf, runs/p1_single_fib_s2000_tf, runs/p1_single_fib_s571_tf, runs/p1_single_lookup_s2000_tf, runs/p1_single_lookup_s571_tf, runs/p1_single_shift_s2000_tf, runs/p1_single_shift_s571_tf

Generated from run directories; numbers are measured, not interpreted. With few seeds, overlapping intervals are not evidence of a difference.


## Multitask generalisation

### p1_single_arith_s2000_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/sequence/arith | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_theta/sequence/arith | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |

### p1_single_arith_s571_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/sequence/arith | 1.000 ± 0.000 | [1.000, 1.000] | 1.000, 1.000, 1.000 |
| test_theta/sequence/arith | 0.925 ± 0.067 | [0.758, 1.092] | 0.903, 0.871, 1.000 |

### p1_single_fib_s2000_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/sequence/fib | 0.421 ± 0.505 | [-0.835, 1.676] | 1.000, 0.190, 0.071 |

### p1_single_fib_s571_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/sequence/fib | 0.290 ± 0.471 | [-0.880, 1.459] | 0.833, 0.024, 0.012 |

### p1_single_lookup_s2000_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/induction/lookup | 0.335 ± 0.019 | [0.287, 0.384] | 0.340, 0.314, 0.352 |

### p1_single_lookup_s571_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/induction/lookup | 0.334 ± 0.006 | [0.319, 0.349] | 0.334, 0.340, 0.328 |

### p1_single_shift_s2000_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/induction/shift | 0.831 ± 0.293 | [0.102, 1.559] | 1.000, 1.000, 0.492 |
| test_theta/induction/shift | 0.561 ± 0.487 | [-0.647, 1.770] | 0.822, 0.862, 0.000 |

### p1_single_shift_s571_tf

| eval set | exact match (mean ± std) | 95% CI | per seed |
|---|---|---|---|
| test/induction/shift | 0.621 ± 0.309 | [-0.145, 1.388] | 0.956, 0.560, 0.348 |
| test_theta/induction/shift | 0.171 ± 0.283 | [-0.532, 0.874] | 0.498, 0.016, 0.000 |
