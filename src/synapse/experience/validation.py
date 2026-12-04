"""Experience validation: the only way a record becomes ``verified``.

The validator does not trust the record or the model that produced it:

* the expected output is recomputed with the task's reference solver
  (``synapse.tasks.families``), which derives it from the prompt alone;
* the split is recomputed from ``(task_id, prompt)``; a record claiming ``train`` for a test
  prompt is rejected, so mislabelled data cannot leak into skill extraction;
* provenance must identify the run, the dataset version and, for neural predictions, the exact
  checkpoint and weights.

A record that fails any check is returned with ``verification.status == "rejected"`` and the
list of issues; it can be stored (failed validation is itself an observation) but knowledge
derivation never reads it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from synapse.experience.records import Experience, Outcome, Verification
from synapse.tasks.data import ALL_SPLITS, SPLIT_VARIANT, assign_split
from synapse.tasks.families import ComposeTask, TaskSpec, TransformTask
from synapse.tasks.vocab import VOCAB_SIZE, VOCAB_VERSION

VERIFIER_VERSION = f"1/{VOCAB_VERSION}"


class ExperienceValidator:
    def __init__(self, specs: Iterable[TaskSpec]) -> None:
        self.specs: Mapping[str, TaskSpec] = {s.task_id: s for s in specs}

    def issues(self, exp: Experience) -> list[str]:
        """Problems that make a record unusable as evidence (empty list: none)."""
        out: list[str] = []
        spec = self.specs.get(exp.task_id)
        if spec is None:
            return [f"unknown task {exp.task_id!r}"]
        if exp.family != spec.family:
            out.append(f"family {exp.family!r} does not match task family {spec.family!r}")
        tokens = [*exp.input, *(exp.prediction or ())]
        if any(not 0 <= t < VOCAB_SIZE for t in tokens):
            out.append("token outside the vocabulary")
        out += self._split_issues(exp, spec)
        prov = exp.provenance
        if prov.run_id is None:
            out.append("provenance: missing run_id")
        if prov.dataset_version is None:
            out.append("provenance: missing dataset_version")
        if exp.prediction is not None:
            if exp.model.kind == "none":
                out.append("a prediction needs a model reference")
            if exp.model.kind == "neural" and not (
                exp.model.checkpoint_id and exp.model.weights_digest
            ):
                out.append("neural prediction without checkpoint id and weights digest")
            if exp.model.kind == "foundation" and not exp.model.weights_digest:
                out.append("foundation-model prediction without a weights digest")
        return out

    def _split_issues(self, exp: Experience, spec: TaskSpec) -> list[str]:
        if exp.split not in ALL_SPLITS:
            return [f"unknown split {exp.split!r}"]
        variant = SPLIT_VARIANT[exp.split]
        if variant not in spec.variants():
            return [f"{exp.task_id} has no {exp.split!r} split"]
        if variant == "standard":
            actual = assign_split(exp.task_id, exp.input)
            if actual != exp.split:
                return [f"split mismatch: recorded {exp.split!r}, prompt belongs to {actual!r}"]
        elif variant == "length" and isinstance(spec, TransformTask | ComposeTask):
            n_ops = 1 if isinstance(spec, TransformTask) else 2
            if len(exp.input) - n_ops <= spec.max_len:
                return ["test_length record with a training-range input length"]
        return []

    def validate(self, exp: Experience) -> Experience:
        """Return a copy with verification, outcome and id filled in."""
        issues = self.issues(exp)
        expected: tuple[int, ...] | None = None
        if not issues:
            try:
                expected = tuple(self.specs[exp.task_id].solve(exp.input))
            except (ValueError, IndexError, KeyError) as err:
                issues.append(f"reference solver failed: {err}")
        if issues:
            verification = Verification(status="rejected", issues=tuple(issues))
            outcome: Outcome = "unknown"
        else:
            assert expected is not None
            passed = None if exp.prediction is None else tuple(exp.prediction) == expected
            verification = Verification(
                status="verified",
                verifier=f"reference_solver:{exp.task_id}",
                verifier_version=VERIFIER_VERSION,
                expected=expected,
                passed=passed,
            )
            outcome = "unknown" if passed is None else ("success" if passed else "failure")
        data = exp.model_dump(exclude={"id", "verification", "outcome"})
        return Experience(**data, verification=verification, outcome=outcome).with_id()
