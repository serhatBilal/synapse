"""Few-shot task prompts for a foundation model.

Demonstrations are always drawn from the **train** split, whatever split the query comes from,
and never equal the query, so a val/test prompt can never appear as its own demonstration and
test examples never leak into prompts. Draws are deterministic in (seed, task, split, index).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from synapse.core.seeding import numpy_generator
from synapse.foundation.adaptation import TrainingExample
from synapse.foundation.codec import few_shot_prompt, parse_output, render_output
from synapse.foundation.engine import FoundationModel, Generation
from synapse.tasks.data import Example, SplitName, sample_example
from synapse.tasks.families import TaskSpec


@dataclass(frozen=True)
class TaskPrompt:
    example: Example
    split: SplitName
    text: str
    demos: tuple[Example, ...]  # the demonstrations actually kept after fitting the context


def draw_demos(spec: TaskSpec, query: Example, k: int, seed: int, tag: str) -> list[Example]:
    rng = numpy_generator(seed, "demos", spec.task_id, tag)
    out: list[Example] = []
    seen = {query.prompt}
    tries = 0
    while len(out) < k:
        tries += 1
        if tries > 1000 * max(1, k):
            raise RuntimeError(f"cannot draw {k} distinct demonstrations for {spec.task_id}")
        ex = sample_example(spec, "train", rng)
        if ex.prompt not in seen:
            seen.add(ex.prompt)
            out.append(ex)
    return out


def build_prompt(
    fm: FoundationModel,
    spec: TaskSpec,
    example: Example,
    split: SplitName,
    k: int,
    seed: int,
    index: int,
    max_new_tokens: int,
) -> TaskPrompt:
    demos = draw_demos(spec, example, k, seed, f"{split}/{index}")
    pairs = [(d.prompt, d.target) for d in demos]
    text, used = fm.fit_prompt(
        lambda j: few_shot_prompt(example.prompt, spec.family, pairs[:j]), k, max_new_tokens
    )
    return TaskPrompt(example, split, text, tuple(demos[:used]))


def training_example(prompt: TaskPrompt, spec: TaskSpec) -> TrainingExample:
    if prompt.split != "train":
        raise ValueError(f"training examples must come from the train split, not {prompt.split}")
    return TrainingExample(prompt.text, f" {render_output(prompt.example.target, spec.family)}\n")


@dataclass(frozen=True)
class Answer:
    prompt: TaskPrompt
    generation: Generation
    prediction: tuple[int, ...] | None  # None: the output could not be parsed

    @property
    def correct(self) -> bool:
        return self.prediction == self.prompt.example.target


def answer(
    fm: FoundationModel,
    prompts: Sequence[TaskPrompt],
    family: str,
    max_new_tokens: int,
    batch_size: int,
) -> list[Answer]:
    gens = fm.generate([p.text for p in prompts], max_new_tokens, batch_size)
    return [Answer(p, g, parse_output(g.text, family)) for p, g in zip(prompts, gens, strict=True)]
