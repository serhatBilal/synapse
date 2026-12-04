"""Deterministic skill induction for the string families (spec section 6.6, first implementation).

Steps 1-5 of the skill-generation lifecycle, by deterministic rules:

1. collect verified **train-split** experiences of one task (``training_pairs``; anything else
   raises ``LeakageError``, and each prompt's split is recomputed from its hash);
2. enumerate programs over ``synapse.knowledge.programs`` up to ``max_depth`` steps;
3. keep the shortest programs consistent with every observed (input, verified output) pair;
4. read preconditions and applicability (alphabet, input lengths, prompt format) from the
   evidence;
5. emit candidate ``Skill`` objects.

Validation on unseen examples (steps 6-9) is done by ``synapse.evaluation.skill_eval`` and the
``SkillLibrary`` lifecycle, not here.

Sources of pairs: ``verified_outcomes`` uses every verified experience (the verified correct
output is an observation of the environment, independent of whether the model was right);
``successful_attempts`` uses only experiences in which the model's prediction passed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from synapse.experience.records import Experience
from synapse.knowledge.programs import PROGRAMS_VERSION, StringProgram, enumerate_programs
from synapse.knowledge.skills import Skill, SkillProvenance
from synapse.tasks.data import assign_split

INDUCER_VERSION = f"enumerative-string/1+{PROGRAMS_VERSION}"
STRING_FAMILIES = {"transform": 1, "compose": 2}  # family -> number of op tokens in the prompt
PairSource = Literal["verified_outcomes", "successful_attempts"]


class LeakageError(RuntimeError):
    """Non-training data was offered to skill extraction."""


class InductionError(RuntimeError):
    pass


@dataclass
class InductionResult:
    task_id: str
    candidates: list[Skill]
    n_pairs: int
    programs_searched: int
    consistent: list[tuple[str, ...]] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


def training_pairs(
    experiences: Sequence[Experience], source: PairSource = "verified_outcomes"
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    pairs = []
    for exp in experiences:
        if exp.split != "train" or assign_split(exp.task_id, exp.input) != "train":
            raise LeakageError(f"experience {exp.id} is not train-split data")
        if not exp.is_verified or exp.verification.expected is None:
            raise InductionError(f"experience {exp.id} is not verified")
        if source == "successful_attempts" and exp.verification.passed is not True:
            continue
        pairs.append((exp.input, exp.verification.expected))
    return pairs


def induce_string_skill(
    experiences: Sequence[Experience],
    *,
    max_depth: int = 2,
    source: PairSource = "verified_outcomes",
    min_pairs: int = 10,
) -> InductionResult:
    """Candidate skills for the single task all ``experiences`` belong to."""
    if not experiences:
        raise InductionError("no experiences")
    task_ids = {e.task_id for e in experiences}
    if len(task_ids) != 1:
        raise InductionError(f"experiences from several tasks: {sorted(task_ids)}")
    task_id = task_ids.pop()
    family = experiences[0].family
    if family not in STRING_FAMILIES:
        raise InductionError(f"no inducer for family {family!r}")
    alphabets = {e.context.get("alphabet") for e in experiences}
    if len(alphabets) != 1 or not isinstance(next(iter(alphabets)), int):
        raise InductionError(f"experiences disagree on, or lack, the alphabet: {alphabets}")
    alphabet = int(next(iter(alphabets)))  # type: ignore[arg-type]
    n_prefix = STRING_FAMILIES[family]

    used = [
        e for e in experiences if source == "verified_outcomes" or e.verification.passed is True
    ]
    pairs = training_pairs(experiences, source)
    result = InductionResult(task_id, [], len(pairs), 0, evidence=[e.node for e in used])
    if len(pairs) < min_pairs:
        return result

    programs = enumerate_programs(max_depth)
    result.programs_searched = len(programs)
    best_len: int | None = None
    for steps in programs:
        if best_len is not None and len(steps) > best_len:
            break
        prog = StringProgram(steps=steps, alphabet=alphabet, n_prefix=n_prefix)
        if all(prog.run(x) == y for x, y in pairs):
            result.consistent.append(steps)
            best_len = len(steps)

    lengths = sorted({len(x) - n_prefix for x, _ in pairs})
    for steps in result.consistent:
        prog = StringProgram(steps=steps, alphabet=alphabet, n_prefix=n_prefix)
        result.candidates.append(
            Skill(
                name=f"{task_id} := {prog.describe()}",
                description=(
                    f"Solve {task_id} by applying {prog.describe()} to the input symbols."
                ),
                preconditions=(
                    f"prompt starts with {n_prefix} op token(s) identifying {task_id}",
                    f"input symbols are in 0..{alphabet - 1}",
                ),
                applicability={
                    "task_ids": [task_id],
                    "family": family,
                    "alphabet": alphabet,
                    "observed_input_lengths": [lengths[0], lengths[-1]],
                },
                required_inputs="token prompt: op tokens followed by symbol tokens",
                procedure=prog,
                expected_outputs="symbol tokens followed by <eos>",
                provenance=SkillProvenance(
                    induced_by=INDUCER_VERSION,
                    source=source,
                    evidence_count=len(pairs),
                    alternatives=len(result.consistent) - 1,
                    runs=tuple(sorted({e.provenance.run_id or "" for e in used} - {""})),
                ),
            )
        )
    return result
