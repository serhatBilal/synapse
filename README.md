# SYNAPSE

A long-term research platform for **experiential and continual learning**: can an AI system turn
verified experience into persistent, transferable capability without catastrophic forgetting?
The full specification is in [`synapse.md`](synapse.md).

**Current status:** Phases 0 (infrastructure), 1 (Neural Research Engine), 2 (experience and
knowledge system) and 3 (Foundation Model Engine, on Qwen2.5-0.5B-Instruct) are implemented and
verified; each has documented limitations. Results so far: sequential-learning baselines,
multitask generalisation, verified experience collection and LoRA adaptation of a small
pretrained model on synthetic tasks ([`EXPERIMENTS.md`](EXPERIMENTS.md), [`reports/`](reports/)).
Next: Phase 4 (learning controller). See [`ROADMAP.md`](ROADMAP.md).

## Setup

Requires Ubuntu with an NVIDIA driver (CUDA 13.x capable) and [uv](https://docs.astral.sh/uv/).
No system packages or CUDA toolkit are needed; PyTorch wheels bundle the CUDA runtime.

```bash
uv sync                      # creates .venv from uv.lock (Python 3.12, torch 2.15.0+cu132)
uv run synapse env-check     # GPU arch support, determinism self-test, matmul benchmark
uv run pytest                # unit + integration tests (GPU tests skip without CUDA)
```

## Running experiments

```bash
uv run synapse run configs/exp/smoke.yaml                 # runs every seed in the config
uv run synapse run configs/exp/smoke.yaml --set params.steps=500 --set device.device=cpu
uv run synapse resume    runs/<name>/<sweep>/seed_<s>     # continue an interrupted run
uv run synapse reproduce runs/<name>/<sweep>/seed_<s>     # re-run from stored config + seed
uv run mlflow ui --backend-store-uri sqlite:///mlruns.db  # browse runs (optional)
```

Phase 1 programme (about 1.5 h on a GTX 1650):

```bash
scripts/run_phase1.sh            # EWC tuning, sequential (5 methods x 3 seeds), multitask, reports
scripts/run_phase1_controls.sh   # single-task controls
uv run synapse report runs/p1_sequential_tf --out reports/my_report.md
```

Phase 2 (about 1 min; needs the Phase 1 multitask Transformer run in `runs/`):

```bash
uv run synapse run configs/exp/p2_collect_tf.yaml   # experiences, statements, skills per seed
uv run synapse report runs/p2_collect_tf --out reports/phase2/tf.md
```

Phase 3 (models are never downloaded implicitly; about 1.5 h for 3 seeds on a GTX 1650):

```bash
uv run synapse fm list                      # catalog, pinned revisions, local status
uv run synapse fm download qwen2.5-0.5b     # ~1 GB into models/ (gitignored), with SHA-256 manifest
uv run synapse fm verify qwen2.5-0.5b
uv run synapse run configs/exp/p3_probe.yaml   # model selection probe (needs all 4 candidates)
uv run synapse run configs/exp/p3_adapt.yaml   # base vs LoRA-adapted, 3 seeds
```

Each run's knowledge store is `runs/<name>/<sweep>/seed_<s>/knowledge.db` (SQLite, append-only);
open it with `synapse.knowledge.base.KnowledgeBase`.

Runs refuse to start from a git tree with uncommitted changes unless
`reproducibility.allow_dirty_git: true`, in which case the diff is saved with the run.

## Documentation

| File | Content |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | modules, interfaces, design decisions |
| [`ROADMAP.md`](ROADMAP.md) | phases, completed and open milestones |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | experiment log (observations kept separate from interpretation) |
| [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md) | literature and hypotheses |
| [`CHANGELOG.md`](CHANGELOG.md) | changes per version |
| [`PLAN_PHASE0_1.md`](PLAN_PHASE0_1.md) | environment assessment and Phase 0/1 plan |
| [`PLAN_PHASE2.md`](PLAN_PHASE2.md) | Phase 2 plan |
| [`PLAN_PHASE3.md`](PLAN_PHASE3.md) | Phase 3 plan (foundation model engine) |
