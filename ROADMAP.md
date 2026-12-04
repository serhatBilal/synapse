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

Deferred from the Phase 1 plan (`PLAN_PHASE0_1.md`; the user chose to move to Phase 2 and widen
Phase 1 coverage later):

- [ ] Transformer (M) (d=256, 6 layers) where (S) fails, first on lookup (plan §4.2)
- [ ] Per-layer weight norms during training (only the global distance to the previous task's
      weights is recorded) (plan §4.3)
- [ ] Held-out composition probe inside the sequential experiment (measured only in P1-MT)
- [ ] Linear recurrences `x_t = a·x_{t-1} + b·x_{t-2}` and the `duplicate` op (only fib and the six
      listed ops exist)
- Decision, not a gap: evaluation sets are regenerated deterministically and identified by a
  SHA-256 digest recorded in every run, instead of being materialised to `.npz` files.

## Phase 2 — Experience and Knowledge System ✅ (2026-12-04)

Plan: `PLAN_PHASE2.md`. Result: `EXPERIMENTS.md` (P2-COLLECT), `reports/phase2/tf.md`.

- [x] Episodic memory: immutable experience records with the spec §6.4 fields, in an
      append-only SQLite store (UPDATE/DELETE rejected by triggers, tested)
- [x] Semantic knowledge storage: versioned statements with status, confidence interval,
      deriving rule and evidence; a `verified` statement must cite verified experiences
- [x] Experience validation: reference-solver verification, split recomputation (mislabelled
      test data rejected), provenance completeness
- [x] Skill data model (spec §6.5 fields) and lifecycle (candidate → validated → approved →
      deprecated, reject, reverify, revise) enforced as a state machine with an event log
- [x] Provenance tracking: graph from statements and skills down to experiences, checkpoints
      (by weights digest) and runs; `trace`
- [x] Deterministic skill inducer for string families: train-split experiences only
      (`LeakageError` otherwise), validation on val, test reported only
- [x] `collect` experiment on the P1-MT Transformer, 3 seeds; reproduction gives the identical
      set of experience ids; greedy decoding equals teacher-forced exact match on every set
- [x] 121 tests; ruff and mypy --strict (src and tests) clean

Not done / limitations (each is a candidate for later work):

- [ ] Causal knowledge store (spec §6.5). Not in the Phase 2 list of §14; needs interventions
      (Phase 4 controller), since co-occurrence alone must not be stored as causation
- [ ] Inducers for sequence and induction families; skill composition (e.g. building a
      held-out composition from approved primitive skills)
- [ ] Statement kinds other than performance (rules, relations) have a schema but no derivation
      rule yet
- [ ] Stores are per run; there is no import/merge of knowledge across runs yet (by design for
      now: no silent contamination of evaluations)
- [ ] Skill policy is a fixed threshold rule (n ≥ 100, accuracy = 1.0 on val); the controller
      that decides when to extract/update skills is Phase 4

## Phase 3 — Foundation Model Engine ✅ (2026-12-04)

Plan: `PLAN_PHASE3.md`. Selected model: Qwen2.5-0.5B-Instruct, fp32 (P3-PROBE).

- [x] Model registry: pinned revisions, explicit `synapse fm download`, SHA-256 manifest
      re-verified on load; no network access or Hub kernels at run time
- [x] Inference abstraction (`FoundationModel`): memory-lean greedy KV-cache decoding, context
      fitting, text codec for every task family
- [x] Adapter management: own LoRA, atomic adapter store with integrity and base-model binding
- [x] Controlled adaptation: adapter-only training (asserted), memory preflight, base digest
      before/after, train-split-only data
- [x] Model experience logging: foundation experiences verified by the reference solvers, model
      identity (base or adapter) in provenance, `derived_from` / `trained_in` edges
- [x] `fm_probe` (P3-PROBE) and `fm_adapt` on 3 seeds (P3-ADAPT), `reports/phase3/`
- [x] 138 tests; ruff and mypy --strict (src and tests) clean

Not done / limitations:

- [ ] Only greedy decoding and exact match; no sampling or calibration of the recorded confidence
- [ ] One adapter at a time; no adapter merging, stacking or per-task routing
- [ ] Adaptation did not yield composition of trained primitives and length generalisation is
      partial (P3-ADAPT); deciding when and what to adapt is the Phase 4 controller
- [ ] Qwen3-0.6B only runs in fp16 on this GPU; larger models need quantisation (not done)

## Phase 4 — Learning Controller ✅ (2026-12-04)

Plan: `PLAN_PHASE4.md`.

- [x] Decision policies: transparent `ControllerPolicy` (`rules/1`), recorded with every decision
- [x] Learning eligibility: STORE admits verified records; REJECT failed validation and
      quarantines unreliable batches; learning reads admitted train-split experience only
- [x] Skill update decisions: EXTRACT, UPDATE (re-verify; deprecate and re-extract on failure)
- [x] Parameter update decisions: ADAPT with the eight §6.7 criteria; strategy ladder with
      cost budget; skip strategies that harmed protected tasks
- [x] Rollback: restore of a pinned checkpoint, weights digest verified; CONSOLIDATE protects
      accepted tasks
- [x] Every decision recorded (append-only, hash-chained, provenance edges)
- [x] `controlled` experiment, 3 modes × 3 seeds (P4-CTRL), `reports/phase4/`
- [x] 151 tests; ruff and mypy --strict (src and tests) clean

Not done / limitations:

- [ ] No `Learner` for the foundation model yet; the controller drives the neural engine only
- [ ] CONSOLIDATE is bookkeeping (pinned checkpoint, protected set, rehearsal source), not a
      separate slow-weight representation (dual-timescale hypothesis, Phase 6)
- [ ] Rules are fixed; learning which strategy works when is later research (spec §4.3)
- [ ] One stream of four string tasks; no noisy-label source beyond mislabelled splits (the
      verifier catches those by construction)

## Phases 5–6

Not started.
