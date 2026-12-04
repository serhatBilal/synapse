"""Executable string programs: the procedure representation of string-transformation skills.

A program is a sequence of primitive steps applied left to right to a list of symbol indices.
The primitives are implemented here, separately from the task generators in
``synapse.tasks.families``, so validating a skill against generated examples checks it against
an independent implementation, not against itself.

The primitive set is deliberately larger than the set of generator ops (it contains
``rotate_right1``, ``caesar1``, ``sort_desc``, which no task uses) so the inducer has to
discriminate. It is still a hand-specified hypothesis space: inducing ``reverse`` from
``reverse`` examples is a search result, not evidence of learning.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product
from typing import Literal

from pydantic import Field, field_validator

from synapse.core.config import StrictModel
from synapse.tasks.vocab import EOS, is_op, sym_id, sym_index

PROGRAMS_VERSION = "string-programs/1"


def _rotate(xs: list[int], k: int) -> list[int]:
    if not xs:
        return xs
    k %= len(xs)
    return xs[k:] + xs[:k]


def _swap_pairs(xs: list[int]) -> list[int]:
    out = list(xs)
    for i in range(1, len(out), 2):
        out[i - 1], out[i] = out[i], out[i - 1]
    return out


PRIMITIVES: dict[str, Callable[[list[int], int], list[int]]] = {
    "reverse": lambda xs, a: list(reversed(xs)),
    "rotate1": lambda xs, a: _rotate(xs, 1),
    "rotate2": lambda xs, a: _rotate(xs, 2),
    "rotate_right1": lambda xs, a: _rotate(xs, -1),
    "caesar1": lambda xs, a: [(x + 1) % a for x in xs],
    "caesar3": lambda xs, a: [(x + 3) % a for x in xs],
    "sort": lambda xs, a: sorted(xs),
    "sort_desc": lambda xs, a: sorted(xs, reverse=True),
    "swap_pairs": lambda xs, a: _swap_pairs(xs),
}


class StringProgram(StrictModel):
    """Prompt ``<op tokens> x1..xn`` -> ``steps(x) <eos>``."""

    kind: Literal["string_program"] = "string_program"
    steps: tuple[str, ...]
    alphabet: int = Field(ge=2)
    n_prefix: int = Field(ge=0)  # number of leading op tokens to skip (1: transform, 2: compose)

    @field_validator("steps")
    @classmethod
    def _known(cls, steps: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [s for s in steps if s not in PRIMITIVES]
        if unknown:
            raise ValueError(f"unknown primitives {unknown}")
        return steps

    def apply(self, xs: Sequence[int]) -> list[int]:
        out = list(xs)
        for step in self.steps:
            out = PRIMITIVES[step](out, self.alphabet)
        return out

    def run(self, prompt: Sequence[int]) -> tuple[int, ...]:
        """Execute on a prompt; raises ValueError if the prompt does not fit the procedure."""
        head, body = prompt[: self.n_prefix], prompt[self.n_prefix :]
        if len(head) != self.n_prefix or not all(is_op(t) for t in head):
            raise ValueError("prompt does not start with the expected op tokens")
        xs = [sym_index(t) for t in body]
        if any(x >= self.alphabet for x in xs):
            raise ValueError("symbol outside the program's alphabet")
        return (*(sym_id(x) for x in self.apply(xs)), EOS)

    def describe(self) -> str:
        return " then ".join(self.steps) if self.steps else "identity"


def enumerate_programs(max_depth: int) -> list[tuple[str, ...]]:
    """All step sequences of length 0..max_depth, shortest first, in a fixed order."""
    names = sorted(PRIMITIVES)
    out: list[tuple[str, ...]] = []
    for depth in range(max_depth + 1):
        out += [tuple(p) for p in product(names, repeat=depth)]
    return out
