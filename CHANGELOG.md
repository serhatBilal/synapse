# Changelog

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
