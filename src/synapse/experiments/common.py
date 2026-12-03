"""Helpers shared by Phase 1 experiments."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from synapse.core.device import check_memory_budget, param_state_bytes
from synapse.evaluation.evaluator import EvalSet
from synapse.neural.models import SequenceModel
from synapse.tasks.data import SplitName, make_eval_set, supported_splits
from synapse.tasks.families import TaskSpec


def check_unique_ids(specs: Sequence[TaskSpec]) -> None:
    ids = [s.task_id for s in specs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate task ids: {sorted(dupes)}")


def prepare_model(model: SequenceModel, specs: Sequence[TaskSpec], device: torch.device) -> None:
    """Fail before training if any task cannot be processed or the model cannot fit in memory."""
    for spec in specs:
        model.check_fits(*spec.max_lengths())
    check_memory_budget(param_state_bytes(model), device)


def build_eval_sets(
    specs: Sequence[TaskSpec],
    splits: Sequence[SplitName],
    n: int,
    seed: int,
    device: torch.device,
) -> dict[str, EvalSet]:
    """Eval sets named ``<split>/<task_id>``; splits a task does not support are skipped."""
    sets: dict[str, EvalSet] = {}
    for spec in specs:
        for split in splits:
            if split in supported_splits(spec):
                name = f"{split}/{spec.task_id}"
                sets[name] = EvalSet(name, make_eval_set(spec, split, n, seed), device)
    return sets
