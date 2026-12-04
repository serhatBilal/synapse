# Changelog

## 0.5.0 — 2026-12-04 — Phase 4

### Added
- `synapse.controller`: `ControllerPolicy` (transparent rules, `rules/1`), `Decision` /
  `Assessment` / `DecisionLog` (append-only, hash-chained decision log with provenance edges),
  `LearningController` (STORE, REJECT, EXTRACT, UPDATE, ADAPT, CONSOLIDATE, ROLLBACK),
  `Learner` protocol and `NeuralLearner` (verified checkpoint restore).
- Knowledge store: additive `decisions` table (digests of stores without decisions unchanged).
- Experiment `controlled` (modes controlled / naive / replay), config `p4_controlled.yaml`,
  result P4-CTRL (`reports/phase4/`), report section.

## 0.4.0 — 2026-12-04 — Phase 3

### Added
- `synapse.foundation`: model registry (pinned catalog, explicit download, SHA-256 manifest);
  `FoundationModel` inference engine (local-only, Hub kernels and remote code disabled, greedy
  KV-cache decoding); text codec `text/v1`; few-shot prompting from the train split; LoRA;
  adapter store; controlled adaptation with memory preflight and base-digest check.
- CLI `synapse fm list|download|verify`.
- Experiments `fm_probe` and `fm_adapt`; configs `p3_probe.yaml`, `p3_adapt.yaml`; results
  P3-PROBE and P3-ADAPT (`reports/phase3/`); report sections for both.
- Dependencies: transformers, huggingface-hub.

### Fixed during development
- transformers fetched and compiled Hub kernels when the model entered training mode; disabled.
- Out-of-memory on 151k-vocabulary models: `generate` kept full score tensors and training
  computed logits for every position; replaced by an own decoding loop and completion-only loss.

## 0.3.0 — 2026-12-04 — Phase 2

### Added
- `synapse.experience`: immutable experience records (spec §6.4 fields, explicit epistemic
  categories), ids that hash the interaction; `ExperienceValidator` (reference-solver
  verification, split recomputation, provenance checks).
- `synapse.knowledge`: append-only SQLite store (UPDATE/DELETE rejected by triggers); episodic
  memory; semantic memory with versioned statements and a verified-evidence rule; skill library
  with an enforced lifecycle and event log; provenance graph with `trace`; string-program DSL and
  a deterministic, train-split-only skill inducer.
- `synapse.evaluation.skill_eval`; Wilson intervals; `collect` section in `synapse report`.
- `synapse.neural.inference`: greedy decoding for MLP and Transformer.
- Experiment `collect`, config `p2_collect_tf.yaml`, result P2-COLLECT (`reports/phase2/`).

### Fixed during development
- Experience ids included the recording run, so a reproduced run produced different ids; the
  id now hashes the interaction only, and each recording run is linked by an edge.
- Checkpoint provenance nodes used the checkpoint id alone (`step_00008000` repeats across
  runs); they now include the weights digest.

## 0.2.0 — 2026-12-04 — Phase 1

### Added
- Task families (transform, compose, sequence, induction) with reference solvers, hash-based
  splits, length / held-out-parameter / held-out-composition tests.
- MLP and decoder-only Transformer; trainer; replay buffer; EWC.
- Independent evaluator, continual-learning metrics, seed aggregation, `synapse report`.
- Experiments `multitask` and `sequential`; configs and scripts for the Phase 1 programme.
- Results P1-SEQ, P1-MT, P1-CTRL (`EXPERIMENTS.md`, `reports/phase1/`).

### Fixed during development
- Replay replayed current-task examples during stage 0, so stage 0 differed from naive; replay
  now starts at stage 1 (caught by the cross-method consistency test).
- `run_phase1.sh` wrote a file into the repository mid-programme; the dirty-tree guard refused
  the next run. Reports are now written after all runs.
- Two reports in one directory overwrote each other's figures; figure names now carry the
  report name.

## 0.1.0 — 2026-12-04 — Phase 0

### Added
- Environment assessment and Phase 0/1 plan (`PLAN_PHASE0_1.md`).
- uv project (Python 3.12.3, torch 2.15.0+cu132 pinned, MLflow 3.18) with lockfile.
- Core infrastructure: config, seeding, device, provenance, checkpoint, tracking, logging.
- Experiment runner with seed sweeps, provenance gate, resume and reproduce; CLI.
- `synapse env-check`; smoke experiment; 36 tests.

### Fixed during development
- PyYAML (YAML 1.1) parses `1e-3` as a string; CLI overrides now coerce such values to float.
- CPU env-check took minutes because of emulated bf16 matmul; the CPU benchmark size is reduced.
