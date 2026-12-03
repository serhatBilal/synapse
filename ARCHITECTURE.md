# Architecture

SYNAPSE is a modular monolith in Python (`src/synapse`). This document describes what exists;
planned components are listed in `ROADMAP.md`, not here.

## Implemented modules (Phase 0)

| Module | Responsibility | Key interface |
|---|---|---|
| `core/config.py` | Typed YAML configs; unknown keys are errors; dotted CLI overrides; canonical config hash | `ExperimentConfig`, `load_config`, `config_hash` |
| `core/seeding.py` | Global seeding, deterministic kernels, named independent RNG streams, RNG state capture | `seed_everything`, `derive_seed`, `torch_generator`, `capture_rng_state` |
| `core/device.py` | Device/dtype resolution with CPU fallback; VRAM budget check; GPU memory/clock/temperature snapshot | `resolve_device`, `check_memory_budget`, `gpu_snapshot` |
| `core/provenance.py` | Git state (commit, dirty, diff) and environment fingerprint | `git_state`, `environment_fingerprint` |
| `core/checkpoint.py` | Atomic, SHA-256-verified checkpoints with lineage and pinning | `CheckpointManager`, `weights_digest` |
| `core/tracking.py` | Tracker protocol; JSONL ground truth; MLflow mirror | `Tracker`, `JsonlTracker`, `MlflowTracker` |
| `core/logging.py` | Console and per-run `events.log` | `configure_console`, `run_logger` |
| `experiments/base.py` | Experiment interface, run context, registry | `Experiment`, `RunContext`, `register_experiment` |
| `experiments/runner.py` | Run lifecycle, seed sweeps, resume, reproduce | `run_experiment`, `resume_run`, `reproduce_run` |
| `experiments/smoke.py` | Infrastructure smoke experiment (not research) | `smoke_regression` |
| `diagnostics.py` | `synapse env-check` | `run_env_check` |
| `cli.py` | Command line entry point | `synapse ...` |

Dependency direction: `cli → experiments → core`. `core` imports nothing from `experiments`.

## Design decisions

1. **Run directory is the source of truth.** Config, environment, metrics, logs, checkpoints and
   summary are plain files. MLflow mirrors them for browsing and can be turned off without
   changing what is recorded.
2. **Experiments own the science, the runner owns everything else.** An experiment declares a
   pydantic `Params` schema and implements `run(ctx)`. Seeding, provenance, tracking, status
   and failure recording are done once, in the runner.
3. **Reproducibility is tested, not claimed.** The tests check that a reproduced run gives a
   bit-identical summary, that a resumed run gives bit-identical final weights compared with an
   uninterrupted run (CPU and GPU), and that a dirty git tree is refused.
4. **Named RNG streams.** `derive_seed(seed, "data", "train")` (SHA-256 based) gives each
   consumer its own stream, so adding a new random component does not change existing data.
   The derivation is pinned by a test; changing it changes every dataset.
5. **Checkpoints.** Weights in safetensors (no pickle); optimizer, RNG and data-generator state
   loaded with `torch.load(weights_only=True)`. Written to a temporary directory and renamed,
   so a crash cannot leave a valid-looking partial checkpoint. `parent_id` lineage and `pinned`
   protection exist for later rollback/consolidation work.
6. **fp32 by default.** On the GTX 1650 (no tensor cores) fp16 GEMM measured ~4x slower than
   fp32; bf16 is ~fp32 speed. Precision is a config option.
7. **Provenance gate.** Runs need a clean git tree (or explicit `allow_dirty_git`, which stores
   the diff). `resume` refuses if the commit changed since the run started.

## Known limitations

- Runs within a sweep execute sequentially in one process; no parallel or multi-GPU execution.
- After a resume, `metrics.jsonl` contains repeated steps for the interval between the last
  checkpoint and the crash; consumers should keep the last record per step.
- `check_memory_budget` only counts parameters, gradients and optimizer state; activation
  memory must be measured per model (planned for Phase 1).
- MLflow 3.18 with SQLite emits SQLAlchemy deprecation warnings; harmless.
