# Architecture

SYNAPSE is a modular monolith in Python (`src/synapse`). This document describes what exists;
planned components are listed in `ROADMAP.md`, not here.

```
cli ──► experiments ──► neural ──► tasks
            │              │
            ├──► evaluation ┘ (evaluation imports tasks + model protocol only, never training)
            └──► core (config, seeding, device, provenance, checkpoint, tracking, logging)
```

`core` imports nothing from the other packages. `evaluation` does not import `neural.training`,
`neural.continual` or any experiment: it can measure a model without trusting its training code.

## Core infrastructure (Phase 0)

| Module | Responsibility | Key interface |
|---|---|---|
| `core/config.py` | Typed YAML configs; unknown keys are errors; dotted CLI overrides; canonical config hash | `ExperimentConfig`, `load_config`, `config_hash` |
| `core/seeding.py` | Global seeding, deterministic kernels, named independent RNG streams, RNG state capture | `seed_everything`, `derive_seed`, `torch_generator`, `numpy_generator` |
| `core/device.py` | Device/dtype resolution with CPU fallback; VRAM budget check; GPU memory/clock/temperature snapshot | `resolve_device`, `check_memory_budget`, `gpu_snapshot` |
| `core/provenance.py` | Git state (commit, dirty, diff) and environment fingerprint | `git_state`, `environment_fingerprint` |
| `core/checkpoint.py` | Atomic, SHA-256-verified checkpoints with lineage and pinning | `CheckpointManager`, `weights_digest` |
| `core/tracking.py` | Tracker protocol; JSONL ground truth; MLflow mirror | `Tracker`, `JsonlTracker`, `MlflowTracker` |
| `core/logging.py` | Console and per-run `events.log` | `configure_console`, `run_logger` |
| `experiments/base.py` | Experiment interface, run context, registry | `Experiment`, `RunContext`, `register_experiment` |
| `experiments/runner.py` | Run lifecycle, seed sweeps, resume, reproduce | `run_experiment`, `resume_run`, `reproduce_run` |
| `diagnostics.py` | `synapse env-check` | `run_env_check` |

## Neural Research Engine (Phase 1)

| Module | Responsibility | Key interface |
|---|---|---|
| `tasks/vocab.py` | One fixed vocabulary (4 specials, 11 op tokens, 32 symbols = 47 tokens), versioned | `VOCAB_SIZE`, `op_id`, `sym_id`, `VOCAB_VERSION` |
| `tasks/families.py` | Task specs with generators and independent reference solvers | `TransformTask`, `ComposeTask`, `SequenceTask`, `InductionTask`, `TaskSpec` |
| `tasks/data.py` | Hash-based splits, evaluation sets, training streams, batching | `assign_split`, `make_eval_set`, `TaskStream`, `collate`, `Batch` |
| `neural/models.py` | MLP and decoder-only Transformer behind `target_logits(batch)` | `SequenceModel`, `build_model`, `MLPConfig`, `TransformerConfig` |
| `neural/training.py` | Optimizer/scheduler registry, masked loss, one training step, weight-change stats | `train_step`, `build_optimizer`, `build_scheduler` |
| `neural/continual.py` | Continual-learning baselines | `ReservoirBuffer`, `EWC` |
| `evaluation/evaluator.py` | Exact match, token accuracy, NLL, ECE on frozen sets | `EvalSet`, `evaluate` |
| `evaluation/metrics.py` | ACC, BWT, FWT, forgetting from the accuracy matrix; seed aggregation with t-intervals | `continual_metrics`, `aggregate` |
| `evaluation/report.py` | Markdown tables and figures from run directories | `write_report` (`synapse report`) |
| `experiments/multitask.py` | Joint training; generalisation to held-out inputs, lengths, rule parameters, compositions | `multitask` |
| `experiments/sequential.py` | Sequential learning with naive / joint / independent / replay / ewc | `sequential` |

### Task families

| Family | Prompt → target | Generalisation splits |
|---|---|---|
| `transform` | `<op> x1..xn → f(x)`; reverse, rotate1/2, caesar3, sort, swap_pairs | test (unseen inputs), test_length |
| `compose` | `<outer> <inner> x → outer(inner(x))` | test, test_length, held-out compositions (as eval tasks) |
| `sequence` | `<seq_rule> x0..x4 → x5..x7` (mod 31); arith, geom, fib | test, test_theta (held-out step/ratio) |
| `induction` | `<ind_rule> a1 b1 .. a4 b4 <qry> q → answer`; shift, lookup | test, test_theta (held-out shift) |

## Design decisions

1. **Run directory is the source of truth.** Config, environment, metrics, logs, checkpoints and
   summary are plain files. MLflow mirrors them and can be turned off.
2. **Experiments own the science, the runner owns everything else.** Seeding, provenance,
   tracking, status and failure recording are implemented once, in the runner.
3. **Reproducibility is tested, not claimed.** Tests check bit-identical reproduction, bit-exact
   resume (Phase 0 smoke run, and sequential runs at stage boundaries), and that a dirty git tree
   is refused.
4. **Named RNG streams.** `derive_seed(seed, "data", "train")` gives each consumer its own stream
   (SHA-256 based, pinned by a test), so adding a random component does not change existing data.
5. **Leakage prevention by construction.** A standard example's split is a hash of
   `(task_id, prompt)`, the same for every seed and consumer. Training streams and the replay
   buffer can only contain train-split prompts; length and theta splits come from input regions
   the training distribution never produces. Tests assert disjointness for every family.
6. **Reference solvers.** Every family has a solver that derives the target from the prompt
   alone, written separately from the generator; it must score 100% on every split. This caught
   nothing so far but rules out ambiguous examples (e.g. a geometric sequence starting at 0).
7. **One model interface.** Models expose `target_logits(batch) -> [B, T, V]`. For the
   Transformer, teacher-forced exact match equals greedy-decoding exact match (if every
   teacher-forced argmax is right, greedy decoding reproduces the same prefix at every step), so
   evaluation needs no generation loop.
8. **Built-in consistency check for continual-learning methods.** Stage 0 of naive, replay, ewc,
   independent and joint is the same computation (same init, same stream, replay starts at stage
   1, EWC penalty starts after stage 0); a test asserts identical stage-0 results.
9. **Hyperparameters are not tuned on reported data.** EWC lambda is selected on a separate seed
   (7) using validation curves only (`scripts/select_ewc_lambda.py`).
10. **fp32 by default.** On the GTX 1650 (no tensor cores) fp16 GEMM measured ~4x slower than
    fp32 (EXPERIMENTS.md, ENV-001).

## Known limitations

- Runs within a sweep execute sequentially in one process; no parallel or multi-GPU execution.
- Sequential runs resume only at stage boundaries; multitask runs resume at checkpoint steps.
  After a resume, `metrics.jsonl` repeats the steps between the last checkpoint and the crash.
- `check_memory_budget` counts parameters, gradients and optimizer state only. Activation memory
  is small at Phase 1 sizes (peak ~130 MiB measured) and is recorded per run (`peak_gpu_mib`).
- Task identity is given by op tokens in the prompt (task-incremental setting). Class- or
  domain-incremental settings without task identity are not implemented.
- The `sequence` family has a small standard input space (~900 prompts per rule); its
  meaningful generalisation test is `test_theta`.
- The EWC Fisher is the empirical Fisher (true targets), a common approximation.
- MLflow 3.18 with SQLite emits SQLAlchemy deprecation warnings; harmless.
