# SYNAPSE experiment report

Sources: runs/p4_controlled, runs/p4_naive, runs/p4_replay

Generated from run directories; numbers are measured, not interpreted. With few seeds, overlapping intervals are not evidence of a difference.






## Learning controller vs uncontrolled updates (Phase 4)

Stream: transform/reverse → transform/caesar3 → transform/rotate2 → transform/swap_pairs → transform/reverse. Test exact match is measured after every stage for reporting only; decisions use val sets. ACC/BWT/forgetting are computed on the first pass through the tasks; 'final' is after the whole stream.

| mode | metric | mean ± std | 95% CI | per seed |
|---|---|---|---|---|
| controlled | acc | 0.991 ± 0.002 | [0.986, 0.996] | 0.989, 0.993, 0.990 |
| controlled | bwt | -0.008 ± 0.004 | [-0.019, 0.003] | -0.011, -0.003, -0.010 |
| controlled | forgetting | 0.009 ± 0.005 | [-0.003, 0.020] | 0.011, 0.003, 0.012 |
| controlled | final mean test EM | 0.991 ± 0.002 | [0.986, 0.996] | 0.989, 0.993, 0.990 |
| controlled | adaptation steps | 7500 ± 0 | [7500, 7500] | 7500, 7500, 7500 |
| naive | acc | 0.251 ± 0.001 | [0.250, 0.252] | 0.251, 0.251, 0.252 |
| naive | bwt | -0.998 ± 0.001 | [-1.001, -0.995] | -0.997, -0.999, -0.998 |
| naive | forgetting | 0.998 ± 0.001 | [0.995, 1.001] | 0.997, 0.999, 0.998 |
| naive | final mean test EM | 0.251 ± 0.000 | [0.251, 0.251] | 0.251, 0.251, 0.251 |
| naive | adaptation steps | 7500 ± 0 | [7500, 7500] | 7500, 7500, 7500 |
| replay | acc | 0.969 ± 0.027 | [0.902, 1.036] | 0.952, 1.000, 0.956 |
| replay | bwt | 0.008 ± 0.011 | [-0.019, 0.036] | 0.003, 0.001, 0.021 |
| replay | forgetting | -0.003 ± 0.006 | [-0.017, 0.011] | 0.001, -0.001, -0.009 |
| replay | final mean test EM | 0.958 ± 0.033 | [0.875, 1.041] | 0.952, 0.994, 0.928 |
| replay | adaptation steps | 7500 ± 0 | [7500, 7500] | 7500, 7500, 7500 |

Final test exact match per task (mean over seeds; per seed in brackets):

| mode | transform/reverse | transform/caesar3 | transform/rotate2 | transform/swap_pairs |
|---|---|---|---|---|
| controlled | 0.991 (0.98, 0.99, 1.00) | 0.994 (0.99, 1.00, 1.00) | 0.989 (1.00, 1.00, 0.97) | 0.989 (0.99, 0.98, 1.00) |
| naive | 1.000 (1.00, 1.00, 1.00) | 0.000 (0.00, 0.00, 0.00) | 0.001 (0.00, 0.00, 0.00) | 0.001 (0.00, 0.00, 0.00) |
| replay | 0.997 (1.00, 1.00, 0.99) | 0.994 (1.00, 0.99, 0.99) | 0.925 (0.99, 0.99, 0.79) | 0.916 (0.82, 1.00, 0.94) |

Decisions per run (per seed):

| mode | STORE | REJECT | EXTRACT | UPDATE | ADAPT | CONSOLIDATE | ROLLBACK |
|---|---|---|---|---|---|---|---|
| controlled | 11, 11, 11 | 5, 5, 5 | 4, 4, 4 | 1, 1, 1 | 4, 4, 4 | 4, 4, 4 | 1, 1, 1 |
| naive | 10, 10, 10 | 5, 5, 5 | 4, 4, 4 | 1, 1, 1 | 5, 5, 5 | 0, 0, 0 | 0, 0, 0 |
| replay | 10, 10, 10 | 5, 5, 5 | 4, 4, 4 | 1, 1, 1 | 5, 5, 5 | 0, 0, 0 | 0, 0, 0 |

Decision log, controlled, seed 42 (STORE/REJECT of experience batches omitted):

| # | decision | rule | explanation |
|---|---|---|---|
| 4 | EXTRACT | `extract/no-approved-skill` | induced 1 candidate(s) from 5000 admitted train experiences (91 programs searched): transform/reverse := reverse -> approved (200/200) |
| 5 | ADAPT | `adapt/below-target` | val exact match 0.000 < target 0.95 with 5000 admitted train experiences (expected value 0.941); strategies in order: naive |
| 6 | CONSOLIDATE | `consolidate/accepted` | attempt 1 (naive) on transform/reverse accepted: val 0.000 -> 1.000; transform/reverse is now protected and its admitted experience is a rehearsal source |
| 10 | EXTRACT | `extract/no-approved-skill` | induced 1 candidate(s) from 5000 admitted train experiences (91 programs searched): transform/caesar3 := caesar3 -> approved (200/200) |
| 11 | ADAPT | `adapt/below-target` | val exact match 0.000 < target 0.95 with 5000 admitted train experiences (expected value 0.941); strategies in order: naive, replay |
| 12 | ROLLBACK | `rollback/protected-harm` | attempt 1 (naive) on transform/caesar3 undone: protected tasks dropped beyond tolerance transform/reverse -1.000; restored checkpoint:s0-transform_reverse-a1-step_00001500@2657186f359f1992 (weights digest verified) |
| 13 | CONSOLIDATE | `consolidate/accepted` | attempt 2 (replay) on transform/caesar3 accepted: val 0.000 -> 1.000; protected drops within tolerance: transform/reverse -0.000; transform/caesar3 is now protected and its admitted experience is a rehearsal source |
| 17 | EXTRACT | `extract/no-approved-skill` | induced 1 candidate(s) from 5000 admitted train experiences (91 programs searched): transform/rotate2 := rotate2 -> approved (200/200) |
| 18 | ADAPT | `adapt/below-target` | val exact match 0.000 < target 0.95 with 5000 admitted train experiences (expected value 0.941); strategies in order: replay |
| 19 | CONSOLIDATE | `consolidate/accepted` | attempt 1 (replay) on transform/rotate2 accepted: val 0.000 -> 1.000; protected drops within tolerance: transform/caesar3 -0.004, transform/reverse -0.000; transform/rotate2 is now protected and its admitted experience is a rehearsal source |
| 23 | EXTRACT | `extract/no-approved-skill` | induced 1 candidate(s) from 5000 admitted train experiences (91 programs searched): transform/swap_pairs := swap_pairs -> approved (200/200) |
| 24 | ADAPT | `adapt/below-target` | val exact match 0.000 < target 0.95 with 5000 admitted train experiences (expected value 0.941); strategies in order: replay |
| 25 | CONSOLIDATE | `consolidate/accepted` | attempt 1 (replay) on transform/swap_pairs accepted: val 0.000 -> 0.982; protected drops within tolerance: transform/caesar3 -0.004, transform/reverse -0.004, transform/rotate2 -0.006; transform/swap_pairs is now protected and its admitted experience is a rehearsal source |
| 29 | UPDATE | `update/reverified` | approved skill transform/reverse := reverse re-verified: val 200/200, consistent with admitted evidence 10000/10000; kept |
| 30 | STORE | `adapt/already-competent` | no parameter update: val exact match 0.996 >= target 0.95; experience stays in memory |
