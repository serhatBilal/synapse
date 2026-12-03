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

## Phase 1 — Neural Research Engine (next)

Detailed plan: `PLAN_PHASE0_1.md` §4.

- [ ] Task generators: sequence reasoning, rule induction, symbolic transformation,
      compositional; hash-based splits with leakage tests; length/composition hold-outs
- [ ] Independent evaluator: exact-match, token accuracy, ECE; CL metrics (ACC, BWT, FWT,
      forgetting) with seed aggregation and confidence intervals
- [ ] MLP model and shared trainer (optimizer/scheduler registry, grad/weight-change stats)
- [ ] Small decoder-only Transformer (d=128, 4 layers, ~0.8M params)
- [ ] Sequential learning experiment: independent, joint, naive fine-tuning, replay, EWC
- [ ] Sanity gate: naive fine-tuning shows forgetting, joint training does not

## Phases 2–6

Not started. See `synapse.md` §14.
