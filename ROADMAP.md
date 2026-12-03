# Roadmap

Phases follow `synapse.md` section 14. A milestone is checked only when implemented **and**
verified by tests or a recorded run.

## Phase 0 — Environment and research infrastructure ✅ (2026-12-04)

- [x] Environment validated: Ubuntu 24.04.5, GTX 1650 (cc 7.5), driver 595.99.02,
      torch 2.15.0+cu132 with native sm_75 kernels (`PLAN_PHASE0_1.md` §1)
- [x] Project structure, uv lockfile, git repository
- [x] Configuration system (pydantic, strict, overrides, hashing)
- [x] Logging (console, per-run events.log, JSONL metrics, MLflow mirror)
- [x] Checkpoint management (atomic, hashed, lineage, resume bit-exact)
- [x] Reproducible experiment runner (seed sweeps, provenance gate, resume, reproduce)
- [x] `synapse env-check` (arch support, determinism self-test, benchmarks)
- [x] 36 tests (unit + integration, including GPU), ruff and mypy --strict clean

## Phase 1 — Neural Research Engine ✅ (2026-12-04, with documented gaps)

Plan: `PLAN_PHASE0_1.md` §4. Results: `EXPERIMENTS.md` (P1-SEQ, P1-MT, P1-CTRL).

- [x] Task generators: transform, compose, sequence, induction; reference solvers; hash-based
      splits with leakage tests; length, held-out-parameter and held-out-composition tests
- [x] Independent evaluator (exact match, token accuracy, NLL, ECE); CL metrics (ACC, BWT, FWT,
      forgetting) with seed aggregation and t-intervals; `synapse report`
- [x] MLP and decoder-only Transformer (~0.8M) behind one interface; shared trainer
- [x] Sequential experiment with naive, joint, independent, replay, EWC; stage-level resume
- [x] Sanity gate passed: naive forgets (BWT −0.99 Transformer, −0.94 MLP), joint does not
- [x] 96 tests; ruff and mypy --strict clean

Exit criteria status (honest):

- "Both models train on all four families": **partially met.** Transformer: string transforms,
  compositions and geom learned (multitask); arith learned alone (3/3 seeds); shift alone in 2 of
  3 seeds; fib alone in 1 of 3 seeds; lookup (associative recall) not learned alone by any seed
  within 2000 steps (stuck at ~0.33).
  MLP: string transforms learned; sequence and induction tasks largely not.
- Sequential experiment reproducible from one command for 3 seeds: met
  (`scripts/run_phase1.sh`).
- Baselines show the expected qualitative ordering: met for naive < replay < joint; **EWC did
  not reduce forgetting** at any tested lambda (P1-SEQ).

Open findings to follow up (each is a candidate experiment, not yet decided):

- [ ] EWC ineffective: wider lambda grid, true Fisher, online EWC (decided post hoc, report as such)
- [ ] arith fails in multitask but not alone at matched budget: identify the mechanism
      (gradient-conflict measurement between tasks is the natural first step)
- [ ] lookup / induction-head formation: longer training, curriculum, or architecture changes
- [ ] Length generalisation is zero: relative position schemes (RoPE/ALiBi) as an ablation
- [ ] Compositional generalisation is zero for held-out pairings
- [ ] More seeds where variance is high (replay, shift, fib, lookup)

## Phase 2 — Experience and Knowledge System (next)

Not started. See `synapse.md` §14.

## Phases 3–6

Not started.
