# SYNAPSE — Environment Assessment and Phase 0 / Phase 1 Plan

Status: **APPROVED 2026-12-04.** Decisions: changes A–C approved; Python = system 3.12.3; MLflow included from the start; code hosted in a private GitHub repository. Phase 0 is implemented (see `ROADMAP.md`).
Date: 2026-12-03. This file answers Section 17 of `synapse.md`. Once approved, its content moves into `ROADMAP.md` and `ARCHITECTURE.md`.

---

## 1. Environment assessment (measured, not assumed)

| Item | Finding | Implication |
|---|---|---|
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-44 (HWE) | Supported. |
| CPU | Intel i7-9750H, 6C/12T, AVX2 + FMA | CPU fallback works for MLP-scale experiments; data generation can run in-process. |
| RAM | 15 GiB total, ~13 GiB available, 4 GiB swap | Enough for everything in Phase 0–1. Matters later for Phase 3 model loading. |
| Disk | 283 GiB free (single LVM volume) | Not a constraint. Budget about 6 GiB for the venv plus about 5 GiB for the uv cache. |
| GPU | GTX 1650 Mobile/Max-Q (TU117), **compute capability 7.5**, 16 SMs, 50 W cap, max SM clock 2100 MHz | Turing, **no tensor cores**. |
| VRAM | 4096 MiB nominal; **3.63 GiB visible to CUDA, ~3.57 GiB free** | The display runs on the Intel iGPU (Xorg uses 4 MiB on NVIDIA), so almost all VRAM is usable. |
| Driver | `nvidia-driver-595-open` 595.99.02 (open kernel module), supports CUDA 13.2 | Current and working. **No driver change needed.** Secure Boot is disabled, so module signing is not an issue. |
| System CUDA toolkit | `nvidia-cuda-toolkit` 12.0 (`/usr/bin/nvcc`) | Not used. PyTorch wheels bundle their own CUDA runtime. Leave it alone. |
| Python | System 3.12.3 only. No `pip`/`ensurepip` (Debian policy). `uv` 0.12.21 is installed. | Use `uv` for a project-local venv and lockfile. No `sudo`, no system pip. |
| Other | git 2.43, docker 29.10, gcc 13.3 | The project directory is **not a git repository** yet. |

### PyTorch/CUDA compatibility (verified in a throwaway venv, since deleted)

- `torch 2.15.0+cu132` (default PyPI wheel) installs and runs. `cuda.is_available() == True`, cuDNN 9.26.
- The compiled arch list includes **`sm_75`**, so this GPU runs native kernels rather than PTX JIT.
- **Deterministic training verified:** with `CUBLAS_WORKSPACE_CONFIG=:4096:8` plus `torch.use_deterministic_algorithms(True)`, two runs of a seeded 4-layer Transformer forward/backward gave identical loss and gradient sums.
- SDPA flash and memory-efficient backends report as enabled.
- **Measured GEMM throughput (dense matmul, 1024² and 4096²), repeated in both orders:**

  | dtype | TFLOPS |
  |---|---|
  | fp32 | **1.76 – 1.98** |
  | bf16 | 1.68 – 1.87 (emulated; ~fp32 speed, half the memory) |
  | fp16 | **0.35 – 0.42** (≈4× *slower* than fp32) |

### Hardware-derived constraints and decisions

1. **Default precision is fp32. fp16 AMP is disabled by default.** The usual "use AMP on small GPUs" advice backfires on TU117 with this cuBLAS build. Precision stays a config option (`fp32|bf16|fp16`), so it can be re-benchmarked if the stack changes.
2. **Compute, not VRAM, is the binding constraint for Phase 1.** A 1M-parameter Transformer with Adam needs about 16 MB of parameter and optimizer state, and activations at batch 256 × 64 tokens take tens of MB. Roughly 6·N·T FLOPs/step ≈ 1e11 means about 0.1 s/step, so a 10k-step run takes about 15 min. A 3-seed × 4-condition sweep of small runs fits in hours, not days.
3. **Thermals:** a 50 W mobile part will clock down under sustained load. The experiment runner logs SM clock, temperature and memory periodically, so throughput anomalies can be explained afterwards.
4. **Pin PyTorch in the lockfile.** CUDA 13 still supports Turing, but a future CUDA release will drop `sm_75`. An unpinned upgrade could silently break the GPU path. Any upgrade must re-run the environment check (§3.1).
5. **Phase 3 preview (not acted on now):** with 3.6 GiB of VRAM, foundation-model candidates are in the ~0.1–1.5B range, using LoRA. QLoRA/4-bit needs bitsandbytes on a GPU without tensor cores, which must be benchmarked, not assumed. No models will be downloaded before Phase 3 approval.

---

## 2. Changes requiring approval

**No system-level changes are required.** No apt packages, no driver or CUDA toolkit changes, no `sudo`.

All proposed changes stay inside the user's home directory:

| # | Change | Scope | Reversible |
|---|---|---|---|
| A | `git init` in `~/Projects/synapse`, plus `.gitignore` (venv, runs, checkpoints, mlruns) | project | yes (`rm -rf .git`) |
| B | Create `.venv` with `uv`, using the system Python **3.12.3** | project | yes |
| C | Install Phase 0–1 dependencies (below) into `.venv`, locked in `uv.lock` | project | yes |
| D | uv cache in `~/.cache/uv` (already 5.3 GiB from the probe) | user | yes (`uv cache clean`) |

**Python version:** the spec says "3.11 or compatible". I recommend the **system 3.12.3** because it is already present and torch 2.15 supports it. Alternative: `uv python install 3.11`, a user-local build that needs no sudo. That costs an extra interpreter without a technical benefit.

### Dependencies for Phase 0–1 (only what is used)

| Package | Why now |
|---|---|
| `torch` (pinned 2.15.0) | models, training |
| `numpy` | task generation (`np.random.Generator` with explicit seeds) |
| `pydantic` ≥2, `pyyaml` | typed, validated experiment configs |
| `safetensors` | checkpoint weights without pickle |
| `mlflow` | experiment tracking (local `sqlite:///mlruns.db` backend; no server) |
| `matplotlib` | accuracy-matrix and forgetting plots |
| `scipy` | confidence intervals / paired tests across seeds |
| dev: `pytest`, `ruff`, `mypy` | tests, lint, type checking |

**Deliberately deferred** to the phase that needs them, so they don't widen the environment early: `transformers`, `peft`, `accelerate` (Phase 3); `faiss` (Phase 2, only if a retrieval need is demonstrated); `scikit-learn` (when a concrete use appears).

---

## 3. Phase 0 — Environment and research infrastructure

Principle: build only modules that Phase 1 immediately exercises. No empty packages for later phases.

### 3.0 Layout (Phase 0 + 1 only)

```
synapse/
├── pyproject.toml  uv.lock  .python-version  .gitignore
├── synapse.md                      # the specification (unchanged)
├── README.md ARCHITECTURE.md ROADMAP.md EXPERIMENTS.md RESEARCH_NOTES.md CHANGELOG.md
├── configs/
│   ├── env_check.yaml
│   └── exp/…                       # experiment configs (Phase 1)
├── src/synapse/
│   ├── core/
│   │   ├── config.py               # pydantic schemas, YAML load, CLI overrides, canonical hash
│   │   ├── seeding.py              # seed everything, determinism flags, RNG state capture/restore
│   │   ├── device.py               # device selection, CPU fallback, GPU memory/clock/temperature sampling
│   │   ├── provenance.py           # environment fingerprint (git SHA + dirty diff, versions, GPU, driver, lock hash)
│   │   ├── checkpoint.py           # atomic, hashed checkpoints (safetensors + JSON manifest)
│   │   ├── logging.py              # structured logging (console + JSONL)
│   │   └── tracking.py             # Tracker protocol; JSONL ground truth + MLflow mirror
│   ├── experiments/
│   │   └── runner.py               # run lifecycle: resolve → fingerprint → run → finalize
│   ├── neural/                     # Phase 1 (Neural Research Engine)
│   ├── tasks/                      # Phase 1 (task generators)
│   ├── evaluation/                 # Phase 1 (independent evaluator + CL metrics)
│   └── cli.py                      # `synapse env-check`, `synapse run <config>`, `synapse report <run>`
├── tests/  unit/ integration/
└── runs/                           # git-ignored run artifacts
```

### 3.1 Environment check (`synapse env-check`)
Turns this assessment into a repeatable command. It records the OS, driver, torch/CUDA/cuDNN versions, arch list, VRAM, a short fp32/fp16 matmul benchmark and a determinism self-test, and writes the results to `runs/env/<timestamp>.json`. Every experiment embeds a short version of this fingerprint.
**Verify:** runs on GPU and with `--device cpu`; fails loudly if `sm_75` is missing from the arch list.

### 3.2 Configuration (`core/config.py`)
- Pydantic v2 models with `extra="forbid"`, so a typo in YAML is an error, not a silently ignored key.
- Precedence: YAML file → `--set a.b=c` overrides. The fully resolved config is written into the run directory.
- **Canonical config hash** (sorted-key JSON → SHA-256) used for run identity and dataset versioning.
- **Verify:** unknown key rejected, override typing, identical configs → identical hash, and any change → a different hash.

### 3.3 Seeding and determinism (`core/seeding.py`)
- `seed_everything(seed)`: Python `random`, NumPy, torch CPU/CUDA. `deterministic=True` sets `use_deterministic_algorithms`, `cudnn.benchmark=False` and `CUBLAS_WORKSPACE_CONFIG` (before CUDA init).
- Named sub-streams derived via `np.random.SeedSequence(seed).spawn` / hashing (`data/train`, `data/test`, `model_init`, `replay`). Changing one component then doesn't shift every other random stream.
- **Verify:** two identical short training runs give bit-identical weights. Different seeds give different weights.

### 3.4 Checkpointing (`core/checkpoint.py`)
- Model weights → `.safetensors`. Optimizer/scheduler state and RNG states → `torch.save` with `weights_only`-compatible content. The manifest JSON holds step, config hash, git SHA, SHA-256 of each file, and parent checkpoint id.
- **Atomic writes** (temp file + `os.replace`), so an interrupted run never leaves a corrupt "latest".
- Lineage via `parent_id` is the foundation for the spec's later rollback/consolidation requirements, without building the controller now.
- **Verify:** save → load round-trip equality. **Resume test: N steps straight equals k steps + resume + (N−k) steps, bit-identical.** A corrupted file is detected by hash.

### 3.5 Tracking and logging (`core/tracking.py`, `core/logging.py`)
- The ground truth is plain files in the run directory: `config.yaml`, `env.json`, `metrics.jsonl`, `events.log`, `checkpoints/`, `summary.json`. They are readable without MLflow, forever.
- MLflow mirrors params, metrics and artifacts through a `Tracker` protocol and can be disabled (`tracking.mlflow: false`). Tests use a null tracker.
- **Verify:** metrics written to JSONL and MLflow agree. A run with MLflow disabled produces the same files.

### 3.6 Experiment runner (`experiments/runner.py`)
- Lifecycle: load config → validate → create `runs/<experiment>/<run_id>/` → fingerprint (refuses, or warns per config, on a **dirty git tree**) → seed → execute the experiment's `run(ctx)` → finalize the summary and status (`completed|failed|interrupted`).
- Seed sweeps (`seeds: [42, 123, 456]`) expand into child runs that share a parent sweep id.
- A pre-flight memory check estimates parameters/optimizer/activation bytes against free VRAM, in line with the spec's "don't start expensive jobs without confirming memory".
- **Verify (integration):** a toy experiment runs for 3 seeds end to end. A rerun from the saved `config.yaml` reproduces `summary.json` exactly.

### Phase 0 exit criteria
`pytest` green, `ruff`/`mypy` clean on `src/`, `synapse env-check` passes on GPU and CPU, and the resume and reproducibility tests pass. All six documentation files exist with real content, no placeholders.

---

## 4. Phase 1 — Neural Research Engine

### 4.1 Task generators (`tasks/`)
All tasks are synthetic, exactly verifiable, and defined by `(family, params, seed)`, which generate unlimited examples.

| Family | Concrete first instance | What it isolates |
|---|---|---|
| Sequence reasoning | Continue a sequence from a hidden recurrence mod *p* (arithmetic, geometric, linear recurrences like `x_t = a·x_{t-1} + b·x_{t-2}`) | inferring a generative rule from a prefix |
| Rule induction | In-context: *k* demonstration pairs `x→f(x)` under a hidden rule (token permutation, shift, map), then a query | in-context induction vs. weight memorization |
| Symbolic transformation | String ops: reverse, rotate-*k*, Caesar shift, sort, duplicate, swap-pairs | learning a fixed transformation |
| Compositional | `f∘g` from the primitives above, with **held-out compositions** (each primitive seen, the pair never seen during training) | systematic generalization |

Shared design:
- A single token vocabulary (symbols, digits, task-op tokens, `SEP`, `PAD`, `EOS`). Examples are `prompt SEP target`, with loss only on the target.
- **Leakage prevention by construction.** Each example has a canonical key. Splits are assigned by a hash of the key, not by sampling order. Separate generalization splits: unseen inputs, unseen compositions, and **longer lengths** (length extrapolation). A unit test asserts `train ∩ val ∩ test = ∅` for every family.
- Dataset version = hash(generator config + generator code version). Fixed eval/test sets are materialized to disk (`.npz` + manifest) so every condition and seed is scored on byte-identical data. Training streams can be generated on the fly.
- **Verify:** same seed gives the same examples, and the ground-truth checker scores the reference solver at 100%.

### 4.2 Models (`neural/models/`)
Smallest viable configurations. VRAM is not limiting, so sizes are chosen for fast seed sweeps.

| Model | Default config | Params | Notes |
|---|---|---|---|
| **MLP** | flattened one-hot fixed-length input → 2×256 hidden, ReLU → per-position output head | ~0.1–0.3M | fixed-length tasks; also usable on CPU; the clean testbed for forgetting dynamics |
| **Transformer (S)** | decoder-only, d=128, 4 layers, 4 heads, FFN 512, context 64, pre-LN, learned positions | ~0.8M | default for all four families |
| **Transformer (M)** | d=256, 6 layers, 8 heads, FFN 1024, context 128 | ~4.8M | only if (S) is capacity-limited on a family (an empirical decision, logged) |

- Written directly in PyTorch (`nn.Module` + `F.scaled_dot_product_attention`), with no Transformers dependency, so attention weights and activations stay inspectable.
- A common `SequenceModel` interface (`forward(tokens) -> logits`), plus a registry so configs choose a model by name.
- Position-encoding choice affects length generalization. Learned positions are the default; RoPE/ALiBi variants are later ablations, not defaults.

### 4.3 Training (`neural/training/`)
- One `Trainer`: optimizer and scheduler from a config registry (AdamW, SGD+momentum; cosine and constant with warmup), gradient clipping, masked cross-entropy, and periodic evaluation through the independent evaluator.
- Records grad norm, per-layer weight norm and **distance from the previous task's weights** (the first step toward the spec's weight-difference analysis).
- Precision defaults to fp32, as measured in §1.
- **Verify:** overfits a 32-example batch to 0 loss (sanity), loss decreases on each family, and the resume test from Phase 0 passes on a real model.

### 4.4 Evaluation (`evaluation/`)
Independent of the trainer: it takes a model handle and frozen test sets and never imports training code.
- Per-task: **exact-sequence accuracy** (primary), token accuracy, and **ECE** on target tokens (calibration).
- Continual-learning metrics from the accuracy matrix `R[i,j]` (accuracy on task *j* after training through task *i*), using the standard definitions (Lopez-Paz & Ranzato 2017; Chaudhry et al. 2018):
  - Average accuracy `ACC = (1/T) Σ_j R[T,j]`
  - Backward transfer `BWT = (1/(T−1)) Σ_{j<T} (R[T,j] − R[j,j])`
  - Forward transfer `FWT = (1/(T−1)) Σ_{j>1} (R[j−1,j] − b_j)`, where `b_j` is a randomly initialized model's score
  - Forgetting `F_j = max_{l<T} R[l,j] − R[T,j]`
  - Sample efficiency: steps/examples to reach a threshold accuracy
- Aggregation across seeds: per-seed values **plus** mean ± std and a t-based 95% CI. With only 3 seeds the CIs will be wide, so reports state this rather than imply significance.
- **Verify:** metrics are unit-tested against hand-computed matrices, including the edge cases (T=1, a perfect learner, total forgetting).

### 4.5 Sequential-learning experiments (Phase 1 deliverable)
Task sequence (example): `reverse → caesar → rotate → sort`, then a held-out `reverse∘caesar` probe. Same data, same budget, seeds 42/123/456.

| Condition | Role |
|---|---|
| Independent per-task models | reference: per-task capacity |
| Joint multitask training | upper bound on retention |
| Naive sequential fine-tuning | lower bound: should show catastrophic forgetting |
| Experience replay (reservoir buffer, fixed size) | first CL baseline |
| EWC (Kirkpatrick et al. 2017) | second CL baseline; validates that the metric pipeline separates methods |

Outputs: the accuracy matrix per seed, an ACC/BWT/FWT/forgetting table, accuracy-over-time plots, and an entry in `EXPERIMENTS.md` that keeps observed results separate from interpretation.

**Phase 1 scientific sanity gate:** before any result is believed, naive fine-tuning must show measurable forgetting, and joint training must not. If the pipeline cannot reproduce that well-known gap, the bug is in the pipeline, not a finding.

### Phase 1 exit criteria
Both models train on all four families, with leakage tests passing. The sequential experiment runs end to end for 3 seeds from one command, reproducibly. The baselines reproduce the qualitative ordering expected from the literature, or a documented explanation exists for why not. Remaining limitations are recorded in `ROADMAP.md`.

---

## 5. Order of work after approval

1. A–C from §2: git init, venv, dependencies, lockfile.
2. Phase 0 modules in dependency order: config → seeding → device/provenance → checkpoint → tracking/logging → runner → `env-check` CLI. Tests are added with each module and run before moving on.
3. Phase 0 documentation, then a checkpoint commit.
4. Phase 1: tasks → evaluator + metrics → MLP + trainer → Transformer → sequential experiment → report.

## 6. Open questions for the user
1. Approve changes A–C (all user-level; nothing system-level)?
2. Python: system 3.12.3 (recommended) or a uv-managed 3.11?
3. MLflow: OK to include now (about 100 MB of dependencies), or start with JSONL-only tracking and add MLflow later behind the same interface?
