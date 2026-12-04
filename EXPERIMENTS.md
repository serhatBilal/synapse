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


## P3-PROBE: foundation-model selection (2026-12-04)

Question: which small open-weight model fits the GTX 1650 (4 GB; 3.63 GiB usable) for inference
**and** LoRA training, and at which precision? Spec §11: selection by measured VRAM and
compatibility, not by assumption. Config `configs/exp/p3_probe.yaml`; final sweep
`runs/p3_probe/20261204T065547915728Z-d3815748` (seed 42). Candidates (Apache-2.0, pinned
revisions, downloaded with `synapse fm download`): SmolLM2-135M-Instruct, SmolLM2-360M-Instruct,
Qwen2.5-0.5B-Instruct, Qwen3-0.6B. Per model and precision, one model in memory at a time: load,
3-shot exact match on 50 val examples of 8 tasks, 1024-token prompt × 4 generation, 5 LoRA steps
(r=8 on q/v, batch 8, gradient checkpointing).

| model/precision | loaded MiB | long-prompt peak | LoRA train peak | s/step | gen tok/s | mean EM | agree w/ fp32 |
|---|---|---|---|---|---|---|---|
| smollm2-135m/fp32 | 521 | 821 | 668 | 0.63 | 156 | 0.052 | |
| smollm2-135m/fp16 | 257 | 424 | 358 | 1.76 | 62 | 0.052 | 0.968 |
| smollm2-360m/fp32 | 1385 | 1889 | 1613 | 1.68 | 82 | 0.087 | |
| smollm2-360m/fp16 | 704 | 968 | 852 | 4.93 | 27 | 0.090 | 0.975 |
| **qwen2.5-0.5b/fp32** | 1885 | 2271 | 2118 | 1.78 | 63 | 0.095 | |
| qwen2.5-0.5b/fp16 | 950 | 1143 | 1102 | 5.47 | 21 | 0.092 | 0.980 |
| qwen3-0.6b/fp32 | out of memory | | | | | | |
| qwen3-0.6b/fp16 | 1137 | 1701 | 1314 | 6.67 | 17 | 0.128 | |

Observations:

- All models produce finite logits in both precisions; LoRA training leaves the base weights
  bit-identical (digest check) in every row.
- fp16 is 2.5–4× slower than fp32 for both generation and training (consistent with ENV-001: the
  TU117 has no tensor cores), and changes 2–3% of greedy outputs.
- Qwen3-0.6B in fp32 exceeded memory in the probe sequence (a standalone check with a single task
  peaked at 2666 MiB in evaluation; the probe's longer prompts/longest batches did not fit).
- Few-shot capability is low for all candidates (mean EM 0.05–0.13 over 8 tasks, n = 50 per task;
  95% intervals per task are about ±0.1 wide). Every model gets 0 on caesar3, compositions,
  arith and fib; lookup 0.34–0.48, reverse 0.04–0.40.
- Two earlier probe runs are kept for the record: the first ran out of memory on every
  151k-vocabulary model (full score tensors in `generate`, full-sequence logits in training;
  fixed), and transformers silently fetched Hub kernels in training mode (disabled; see
  ARCHITECTURE decision 17). Their numbers are superseded by this run.

Decision: **Qwen2.5-0.5B-Instruct, fp32.** It is the largest candidate that runs every stage
in fp32 with headroom (peak 2271 MiB of 3717 MiB), at fp32 speed. Qwen3-0.6B's higher mean EM
(0.128 vs 0.095) is within noise at n = 50 and comes from 2 tasks; it would require fp16
(3.8× slower training, ~3× slower generation, numerically different outputs).

## P3-ADAPT: LoRA adaptation of the foundation model (2026-12-04)

Question: does the Phase 3 pipeline (verified local model → few-shot prompts → bounded LoRA
adaptation → saved/reloaded adapter → verified experiences) work end to end, and what does
adaptation change on trained tasks, harder test splits and untrained tasks?

Setup: `configs/exp/p3_adapt.yaml`, Qwen2.5-0.5B-Instruct @7ae5576 (fp32), 3-shot prompts
(demonstrations from train only), greedy decoding, 100 examples per split and task. LoRA r = 8,
α = 16 on all attention and MLP projections (4.40M trainable parameters, 0.9% of the model);
300 steps, batch 8, lr 5e-4, training examples from the train split of the 14 Phase 1 training
tasks. Untrained controls: compose rotate1.reverse and caesar3.swap_pairs. Seeds 42, 123, 456.
Run `runs/p3_adapt/20261204T071453993531Z-3e3e6367`; report `reports/phase3/fm.md`.

Checks (all seeds): base weights bit-identical after training; adapter saved, reloaded through
its integrity checks; adapter-off outputs identical to the base outputs on 256 prompts; training
peak 2177 MiB; 2950 experiences per seed, all verified by the reference solvers.

Results (mean over seeds of the per-seed task mean; ± is the SD over seeds):

| group | tasks | base | adapted | delta |
|---|---|---|---|---|
| trained tasks, val | 14 | 0.079 ± 0.003 | 0.444 ± 0.009 | +0.366 |
| trained tasks, test | 14 | 0.082 ± 0.006 | 0.444 ± 0.013 | +0.362 |
| trained tasks, test_length | 9 | 0.026 ± 0.002 | 0.155 ± 0.020 | +0.129 |
| trained tasks, test_theta | 3 | 0.023 ± 0.007 | 0.282 ± 0.031 | +0.258 |
| untrained tasks, val | 2 | 0.003 | 0.005 | +0.002 |
| untrained tasks, test | 2 | 0.005 | 0.003 | −0.002 |
| untrained tasks, test_length | 2 | 0.000 | 0.000 | 0.000 |

Observations:

- Large gains on single transforms and lookup (test: reverse 0.14 → 0.94, caesar3 0.00 → 0.93,
  rotate1 0.36 → 0.99, lookup 0.44 → 0.98); moderate on sort, swap_pairs (≈ 0.6) and
  rotate1.swap_pairs; small or none on reverse.caesar3, caesar3.rotate1, fib, geom (in
  distribution) and shift (0.07 → 0.09).
- Length generalisation is weak: gains on test_length are a third or less of the in-distribution
  gains, except rotate1 (0.23 → 0.83).
- The two untrained compositions stay at ≈ 0 although both of their components are trained
  tasks; no measurable interference either (n = 100, the intervals include 0).
- Parse rates are ≥ 0.95 for base and adapted models in every cell, so the gains are not a
  formatting effect.

Interpretation (limited): adaptation raised exact match on held-out examples of the trained
distributions. It did not produce composition of trained primitives, and length generalisation
is partial. This is not evidence of a new general capability (spec §6.3).

## P4-CTRL: hybrid learning controller vs uncontrolled updates (2026-12-04)

Question: does the Phase 4 controller run end to end (admission, skills, update decisions,
review, rollback) and how do its outcomes compare with uncontrolled updates on the same data?

Setup: `configs/exp/p4_controlled.yaml`; Transformer as in P1-SEQ (~0.8M parameters); stream
reverse → caesar3 → rotate2 → swap_pairs → reverse (revisit). Per stage the current model
attempts 5000 train and 200 val examples, plus 50 mislabelled records (val prompts labelled as
train). Training data = admitted train experience from episodic memory (5000 per task, not a
fresh stream as in P1-SEQ, so numbers are not directly comparable with P1-SEQ). 1500 steps per
attempt, batch 128, AdamW 1e-3. Policy `rules/1` (target 0.95, min gain 0.2, protected tolerance
0.05, strategies naive → replay, replay fraction 0.5, budget 3000 steps per event). Baselines:
`naive` and `replay` update after every stage (including the revisit) and keep every update.
Seeds 42, 123, 456. Runs `runs/p4_{controlled,naive,replay}/…`; report
`reports/phase4/controller.md`.

Results (test exact match, reported only; mean ± SD over seeds, per seed in the report):

| mode | ACC (first pass) | BWT | final mean (after revisit) | adaptation steps |
|---|---|---|---|---|
| controlled | 0.991 ± 0.002 | −0.008 ± 0.004 | 0.991 ± 0.002 | 7500 |
| naive | 0.251 ± 0.001 | −0.998 ± 0.001 | 0.251 ± 0.000 | 7500 |
| replay | 0.969 ± 0.027 | +0.008 ± 0.011 | 0.958 ± 0.033 | 7500 |

Observations:

- The decision sequence was identical in all three controlled seeds: per stage, REJECT of the 50
  mislabelled records and STORE of the verified ones; EXTRACT approved the correct program for
  each of the four tasks (val 200/200); at stage 1 the naive attempt on caesar3 dropped the
  protected task reverse from 1.00 to 0.00 (val) and was rolled back (weights digest verified),
  the replay attempt was consolidated; at stages 2–3 naive was skipped because of that rollback;
  at the revisit, UPDATE re-verified the reverse skill (10000/10000 admitted evidence) and no
  parameter update was made (val 0.996 ≥ target).
- No mislabelled record was admitted in any run (validator: split mismatch).
- Naive fine-tuning forgets almost completely, as in P1-SEQ.
- Controlled and replay used the same number of steps: the controller spent 1500 steps on the
  rolled-back naive attempt and saved 1500 at the revisit. The replay baseline's extra update at
  the revisit lowered swap_pairs from 1.00 to 0.94 on seed 456.
- Controlled vs replay: the means differ (0.991 vs 0.958) but the 95% intervals overlap and the
  gap comes from two replay seeds with one weak task each (rotate2 0.79 on seed 456, swap_pairs
  0.82 on seed 42); the controller would have accepted those updates too (gain ≫ 0.2). With
  3 seeds this is **not** evidence that the controller beats replay.

Interpretation (limited): the controller's rules behave as specified and its decisions are
fully traceable; on this stream its retention matches rehearsal because its fallback *is*
rehearsal from admitted experience. What it adds here is the gate (no unreliable data, no
update when competent) and recoverability (rollback), not a better learning algorithm.
