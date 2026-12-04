"""Skill evaluation on frozen example sets.

Like ``evaluator.py``, this module trusts nothing the skill says about itself: it runs the
skill's procedure on examples it is given and compares the output with the task generator's
target. The procedure (``synapse.knowledge.programs``) and the generator
(``synapse.tasks.families``) are separate implementations.
"""

from __future__ import annotations

from collections.abc import Sequence

from synapse.evaluation.metrics import wilson_interval
from synapse.knowledge.skills import FailureCase, Skill, ValidationRecord
from synapse.tasks.data import Example, dataset_digest

SKILL_EVALUATOR = "skill_eval/1"


def evaluate_skill(
    skill: Skill, examples: Sequence[Example], split: str, max_failures: int = 10
) -> ValidationRecord:
    if not examples:
        raise ValueError("no examples to evaluate on")
    task_ids = {ex.task_id for ex in examples}
    if len(task_ids) != 1:
        raise ValueError(f"examples from several tasks: {sorted(task_ids)}")
    passed = 0
    failures: list[FailureCase] = []
    for ex in examples:
        try:
            produced: tuple[int, ...] | None = skill.procedure.run(ex.prompt)
            error = None
        except ValueError as err:
            produced, error = None, str(err)
        if produced == ex.target:
            passed += 1
        elif len(failures) < max_failures:
            failures.append(
                FailureCase(input=ex.prompt, expected=ex.target, produced=produced, error=error)
            )
    return ValidationRecord(
        split=split,
        task_id=task_ids.pop(),
        n=len(examples),
        passed=passed,
        interval=wilson_interval(passed, len(examples)),
        dataset_version=dataset_digest(examples),
        evaluator=SKILL_EVALUATOR,
        failures=tuple(failures),
    )
