"""Shared builders for Phase 2 tests (experience records)."""

from typing import Any

from synapse.experience.records import Experience, ModelRef, Provenance
from synapse.tasks.data import Example, make_eval_set
from synapse.tasks.families import TaskSpec, TransformTask

SPEC = TransformTask(op="reverse", max_len=6, length_extra=2)
NEURAL = ModelRef(kind="neural", name="m", checkpoint_id="ck", weights_digest="wd")
PROV = Provenance(
    run_id="run1",
    git_commit="abc",
    config_hash="h",
    environment_digest="e",
    seed=0,
    dataset_version="d",
)


def make_exp(
    ex: Example,
    split: str,
    spec: TaskSpec = SPEC,
    prediction: tuple[int, ...] | None = None,
    **kw: Any,
) -> Experience:
    fields: dict[str, Any] = {
        "task_id": spec.task_id,
        "family": spec.family,
        "split": split,
        "context": spec.model_dump(mode="json"),
        "input": ex.prompt,
        "prediction": prediction,
        "model": NEURAL if prediction is not None else ModelRef(kind="none", name="obs"),
        "provenance": PROV,
    }
    fields.update(kw)
    return Experience(**fields)


def examples(split: str = "train", n: int = 5, spec: TaskSpec = SPEC) -> list[Example]:
    return make_eval_set(spec, split, n, seed=0)  # type: ignore[arg-type]
