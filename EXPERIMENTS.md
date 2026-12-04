# Experiments

Each entry separates **observations** (measured numbers, with run ids) from **interpretation**.
Full tables (mean ± std, 95% t-interval, per-seed values) and figures are in `reports/phase1/`
and `reports/phase2/`. All Phase 1 and 2 results use seeds 42, 123, 456 unless stated otherwise. Three seeds give wide
intervals; per-seed values are listed to make that visible.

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

## P1-SEQ: sequential learning (2026-12-04)

Setup: four string transformations learned in order: reverse → caesar3 → rotate2 → swap_pairs.
1500 steps per task, batch 128, AdamW 1e-3 (optimizer reset per task). Metrics on the test
split (exact match). Configs: `configs/exp/p1_sequential_{tf,mlp}.yaml`; script:
`scripts/run_phase1.sh`. EWC lambda chosen on tuning seed 7 from validation curves only, from
{10, 100, 1000, 10000}: Transformer 1000, MLP 10. Replay: reservoir buffer of 2000 examples, half
of each batch from stage 1 on.

Observations, Transformer (~0.8M parameters), ACC / BWT, mean ± std over 3 seeds:

| method | ACC | BWT | learning acc |
|---|---|---|---|
| naive | 0.249 ± 0.001 | −0.993 ± 0.002 | 0.994 |
| replay | 0.918 ± 0.096 (0.809, 0.988, 0.958) | −0.006 ± 0.008 | 0.923 |
| ewc | 0.248 ± 0.001 | −0.992 ± 0.004 | 0.992 |
| joint | 0.997 ± 0.002 | 0.003 ± 0.005 | 0.994 |
| independent | 0.997 ± 0.002 | 0 (by construction) | 0.997 |

Observations, MLP (~0.39M parameters):

| method | ACC | BWT | learning acc |
|---|---|---|---|
| naive | 0.251 ± 0.001 | −0.944 ± 0.006 | 0.958 |
| replay | 0.479 ± 0.011 | −0.622 ± 0.008 | 0.945 |
| ewc | 0.245 ± 0.001 | −0.933 ± 0.011 | 0.946 |
| joint | 0.909 ± 0.017 | 0.014 ± 0.004 | 0.899 |
| independent | 0.960 ± 0.009 | 0 (by construction) | 0.960 |

FWT is 0.000 for every method: no task is solved at all before it is trained (exact match
needs the task's op token to be interpreted).

Sanity gate (PLAN §4.5): **passed** for both models. Naive fine-tuning forgets almost
completely (BWT ≈ −0.99 / −0.94); joint training does not (BWT ≈ 0).

Interpretation:

- Replay removes most forgetting in the Transformer but costs acquisition: on seed 42,
  rotate2 reached only 0.75 (half of each batch is replay). In the MLP, replay halves
  forgetting but does not prevent it.
- **EWC gave no measurable benefit in either model at any tested lambda** (tuning: mean final
  val exact match 0.238–0.251 for all four values, Transformer). Diagnostic: the empirical
  Fisher becomes very small once a task is fit with near-zero loss (seed 42: caesar3 Fisher sum 3.6
  vs. 45–158 for the other tasks), so the penalty stays ~0.06–0.3 while the new task is learned.
  This is consistent with known limitations of the empirical Fisher (RESEARCH_NOTES.md), but the
  cause has not been isolated. Open follow-ups (decided after seeing these results, so to be
  reported as such): wider lambda grid, true Fisher, online EWC.
- With task identity given by op tokens, the forgetting here is the network overwriting shared
  computation rather than confusing tasks; this is the task-incremental setting.

## P1-MT: multitask generalisation (2026-12-04)

Setup: one model trained on a uniform mixture of 14 tasks from all four families for 8000 steps
(batch 128, cosine schedule). Evaluated on unseen inputs (test), longer inputs (test_length,
+1 to +4 symbols), held-out rule parameters (test_theta) and two compositions never trained on.
Configs: `configs/exp/p1_multitask_{tf,mlp}.yaml`.

Observations, Transformer (mean over 3 seeds):

| eval | exact match |
|---|---|
| test, 5 string transforms and 4 trained compositions | 0.998–1.000 |
| test_length, all string tasks | 0.000 |
| held-out compositions (rotate1∘reverse, caesar3∘swap_pairs) | 0.008, 0.001 |
| sequence/geom test / test_theta | 0.991 / 0.978 |
| sequence/arith test / test_theta | 0.004 / 0.000 |
| sequence/fib test | 0.032 |
| induction/shift test / test_theta | 0.111 / 0.001 |
| induction/lookup test | 0.617 ± 0.281 (0.368, 0.922, 0.560) |

MLP: string transforms 0.14–0.81 (reverse 0.14), sequence and induction tasks ≤ 0.07 except
lookup 0.32, all length and held-out-composition sets ≤ 0.012.

Interpretation:

- Generalisation to unseen inputs of the same length is near perfect for the Transformer on
  string tasks; **length generalisation is zero** (learned absolute positions: positions beyond
  the training range were never trained) and **compositional generalisation is absent**: both
  primitives of each held-out composition were trained as outer and as inner, yet the unseen
  pairing is not solved.
- geom generalises to held-out ratios (0.98), i.e. a rule is applied rather than memorised.
- arith, fib and shift fail in multitask training; see P1-CTRL.

## P1-CTRL: single-task controls (2026-12-04)

Question: is the multitask failure on arith/fib/shift caused by the smaller per-task budget
(1/14 of the examples) or by training them together with other tasks? Each task was trained
alone with the multitask model/optimizer/schedule, with matched examples (571 steps ≈ 73k
examples, as in multitask) and with 2000 steps. Script: `scripts/run_phase1_controls.sh`; report:
`reports/phase1/single_task_controls_tf.md`. This experiment was designed after seeing P1-MT.

| task | multitask | alone, 571 steps | alone, 2000 steps |
|---|---|---|---|
| arith test / test_theta | 0.004 / 0.000 | **1.000 / 0.925** | 1.000 / 1.000 |
| shift test / test_theta | 0.111 / 0.001 | 0.621 (0.956, 0.560, 0.348) / 0.171 | 0.831 (1.0, 1.0, 0.492) / 0.561 |
| fib test | 0.032 | 0.290 (0.833, 0.024, 0.012) | 0.421 (1.0, 0.190, 0.071) |
| lookup test | 0.617 | 0.334 | 0.335 |

Interpretation:

- **arith: budget does not explain the failure.** Alone, every seed learns it with the same
  number of examples, including held-out steps. Training together with the other 13 tasks
  prevents it within 8000 steps. The mechanism (gradient interference, capacity, optimisation
  dynamics of the mixture) is not identified.
- shift and fib are strongly seed-dependent even alone (sudden transitions in some seeds, none in
  others), so their multitask result cannot be attributed with 3 seeds.
- lookup is better in multitask (0.62) than alone (0.33, no seed escapes ~0.33 in 2000 steps):
  a possible positive transfer, with high variance across seeds. Not established.

## P2-COLLECT: verified experience collection (2026-12-04)

Question: does the Phase 2 system record, verify and organise experience end to end, reproducibly,
without leakage? Config `configs/exp/p2_collect_tf.yaml`; sweep
`runs/p2_collect_tf/20261204T042250964710Z-fb776739` (commit 2e7d688); report
`reports/phase2/tf.md`. Each seed uses the P1-MT Transformer trained with the same seed
(checkpoint `step_00008000`, SHA-256 verified on load) and attempts the 14 trained tasks plus
the 2 held-out compositions: 500 train, 200 val, 200 test, 200 test_length, 200 test_theta
distinct examples per task where the split exists (fewer for sequence tasks, whose input space is
small). Skill policy: approve if val n ≥ 100 and accuracy = 1.0.

Observations (identical across seeds unless stated):

- 16,225 experiences per seed, **0 rejected** by the validator; 62 (task, split) sets, 62
  performance statements; 56,220 provenance edges. About 19 s per seed on the GTX 1650.
- Greedy-decoding exact match equalled the teacher-forced evaluator's exact match on all 62 sets
  in all 3 seeds (the run fails otherwise).
- Model performance on these fresh examples matches P1-MT, e.g. test lookup 0.635 (0.390, 0.930,
  0.585) vs 0.617 in P1-MT; arith 0.004; held-out compositions ≤ 0.02; every test_length set 0.000.
- Skill induction (11 string tasks, including the 2 held-out compositions): 11 approved skills
  (one per task), 4 candidates rejected as redundant equivalents (e.g. `caesar3 then swap_pairs`
  vs `swap_pairs then caesar3`; `reverse then rotate1` vs `rotate_right1 then reverse`), 0
  candidates failed validation. Approved skills: val 200/200, test 500/500, test_length 1.00.
- Every approved skill's provenance trace reaches only train-split experiences, the checkpoint
  (`step_00008000@<weights digest>`) and the run.
- Reproducing seed 42 (`synapse reproduce`) gave the identical set of 16,225 experience ids and an
  identical collection/skill summary.

Interpretation:

- The Phase 2 deliverable works as specified: experiences are recorded with provenance, verified
  independently of the model, organised into versioned statements and lifecycle-managed skills,
  and the whole collection is reproducible.
- **The skill results are not evidence of learning.** The inducer searches a hand-specified
  primitive set that contains the generator's ops, and it reads the verified outputs (environment
  feedback), not the model's predictions. Perfect test and test_length scores follow from the
  construction: programs are length-agnostic. The useful findings are narrower: the inducer
  discriminates among 9 primitives and 81 two-step programs, and it detects behavioural
  equivalences.
- The contrast that EXP-001 must measure fairly is visible: on held-out compositions and longer
  inputs, the external skill library solves what the network does not (≤ 0.02 and 0.000). Any
  claim about hybrid learning has to control for the prior built into the primitive set and give
  every condition equivalent information (spec §9).

