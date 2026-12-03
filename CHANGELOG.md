# Changelog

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
