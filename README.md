# SYNAPSE

A long-term research platform for **experiential and continual learning**: can an AI system turn
verified experience into persistent, transferable capability without catastrophic forgetting?
The full specification is in [`synapse.md`](synapse.md).

**Current status:** Phase 0 (infrastructure) and Phase 1 (Neural Research Engine) are complete,
with documented gaps. First results: sequential-learning baselines and multitask generalisation
on synthetic tasks ([`EXPERIMENTS.md`](EXPERIMENTS.md), [`reports/phase1/`](reports/phase1/)).
Phase 2 (experience and knowledge system) has not started. See [`ROADMAP.md`](ROADMAP.md).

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
