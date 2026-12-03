"""Task families (synapse.md section 9).

Each task spec is a pydantic model that can

* ``sample(rng, variant)`` an example as token ids ``(prompt, target)``, where the target ends
  with ``EOS``;
* ``solve(prompt)``: compute the target from the prompt alone. This reference solver is
  written independently of ``sample``. The tests require it to score 100% on generated
  examples, which catches ambiguous or inconsistent examples (e.g. a geometric sequence that
  starts with 0, where the ratio cannot be inferred).

Variants:

* ``standard``: the training distribution. Its examples are divided into train/val/test by a
  hash of the prompt (see ``synapse.tasks.data``).
* ``length``: longer inputs than ever seen in training (length generalisation).
* ``theta``: hidden rule parameters held out from training entirely (rule generalisation,
  as opposed to memorisation).

Prompt formats::

    transform   <op> x1 .. xn                         -> f(x) <eos>
    compose     <outer> <inner> x1 .. xn              -> outer(inner(x)) <eos>
    sequence    <seq_rule> x0 .. x(k-1)               -> xk .. x(k+m-1) <eos>
    induction   <ind_rule> a1 b1 .. an bn <qry> q     -> answer <eos>
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from synapse.core.config import StrictModel
from synapse.tasks.vocab import EOS, N_SYMBOLS, QRY, op_id, op_name, sym_id, sym_index

Variant = Literal["standard", "length", "theta"]
StringOp = Literal["reverse", "rotate1", "rotate2", "caesar3", "sort", "swap_pairs"]


def apply_string_op(op: str, xs: Sequence[int], alphabet: int) -> list[int]:
    x = list(xs)
    if op == "reverse":
        return x[::-1]
    if op == "rotate1":
        return x[1:] + x[:1]
    if op == "rotate2":
        k = 2 % len(x) if x else 0
        return x[k:] + x[:k]
    if op == "caesar3":
        return [(s + 3) % alphabet for s in x]
    if op == "sort":
        return sorted(x)
    if op == "swap_pairs":
        out = x[:]
        for i in range(0, len(x) - 1, 2):
            out[i], out[i + 1] = x[i + 1], x[i]
        return out
    raise ValueError(f"unknown string op {op!r}")


def _syms(xs: Sequence[int]) -> list[int]:
    return [sym_id(int(s)) for s in xs]


def _idx(tokens: Sequence[int]) -> list[int]:
    return [sym_index(t) for t in tokens]


class _StringTaskBase(StrictModel):
    alphabet: int = Field(default=16, ge=2, le=N_SYMBOLS)
    min_len: int = Field(default=4, ge=2)
    max_len: int = Field(default=8, ge=2)
    length_extra: int = Field(default=4, ge=0)  # length-generalisation range above max_len

    @model_validator(mode="after")
    def _check_lengths(self) -> _StringTaskBase:
        if self.max_len < self.min_len:
            raise ValueError("max_len must be >= min_len")
        return self

    def variants(self) -> tuple[Variant, ...]:
        return ("standard", "length") if self.length_extra > 0 else ("standard",)

    def _draw_input(self, rng: np.random.Generator, variant: Variant) -> list[int]:
        if variant == "standard":
            n = int(rng.integers(self.min_len, self.max_len + 1))
        elif variant == "length" and self.length_extra > 0:
            n = int(rng.integers(self.max_len + 1, self.max_len + self.length_extra + 1))
        else:
            raise ValueError(f"{self.__class__.__name__} does not support variant {variant!r}")
        return [int(v) for v in rng.integers(0, self.alphabet, n)]

    @property
    def _longest(self) -> int:
        return self.max_len + self.length_extra


class TransformTask(_StringTaskBase):
    family: Literal["transform"] = "transform"
    op: StringOp

    @property
    def task_id(self) -> str:
        return f"transform/{self.op}"

    def sample(self, rng: np.random.Generator, variant: Variant) -> tuple[list[int], list[int]]:
        xs = self._draw_input(rng, variant)
        return [op_id(self.op), *_syms(xs)], [
            *_syms(apply_string_op(self.op, xs, self.alphabet)),
            EOS,
        ]

    def solve(self, prompt: Sequence[int]) -> list[int]:
        return [*_syms(apply_string_op(op_name(prompt[0]), _idx(prompt[1:]), self.alphabet)), EOS]

    def max_lengths(self) -> tuple[int, int]:
        return 1 + self._longest, self._longest + 1


class ComposeTask(_StringTaskBase):
    """``outer(inner(x))``. Generalisation is tested on compositions absent from training."""

    family: Literal["compose"] = "compose"
    outer: StringOp
    inner: StringOp

    @property
    def task_id(self) -> str:
        return f"compose/{self.outer}.{self.inner}"

    def sample(self, rng: np.random.Generator, variant: Variant) -> tuple[list[int], list[int]]:
        xs = self._draw_input(rng, variant)
        ys = apply_string_op(
            self.outer, apply_string_op(self.inner, xs, self.alphabet), self.alphabet
        )
        return [op_id(self.outer), op_id(self.inner), *_syms(xs)], [*_syms(ys), EOS]

    def solve(self, prompt: Sequence[int]) -> list[int]:
        outer, inner = op_name(prompt[0]), op_name(prompt[1])
        xs = _idx(prompt[2:])
        ys = apply_string_op(outer, apply_string_op(inner, xs, self.alphabet), self.alphabet)
        return [*_syms(ys), EOS]

    def max_lengths(self) -> tuple[int, int]:
        return 2 + self._longest, self._longest + 1


def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % d for d in range(2, int(n**0.5) + 1))


class SequenceTask(StrictModel):
    """Continue a sequence generated by a hidden recurrence modulo ``modulus``.

    Hidden parameter (theta): ``arith`` x_t = x_{t-1} + d, theta = d in 1..p-1;
    ``geom`` x_t = a * x_{t-1} with x_0 != 0, theta = a in 2..p-1; ``fib`` x_t = x_{t-1} +
    x_{t-2}, no theta. The standard input space is small (about p^2 distinct prompts), so the
    ``theta`` hold-out, not the hash split, is the meaningful generalisation test here.
    """

    family: Literal["sequence"] = "sequence"
    rule: Literal["arith", "geom", "fib"]
    modulus: int = Field(default=31, ge=3, le=N_SYMBOLS)
    prompt_terms: int = Field(default=5, ge=2)
    predict_terms: int = Field(default=3, ge=1)
    holdout_theta: tuple[int, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> SequenceTask:
        if self.rule == "geom" and not _is_prime(self.modulus):
            raise ValueError("geom requires a prime modulus (ratio must be invertible)")
        if self.holdout_theta:
            valid = set(self._theta_range())
            if not valid:
                raise ValueError(f"rule {self.rule!r} has no hidden parameter to hold out")
            bad = set(self.holdout_theta) - valid
            if bad:
                raise ValueError(f"holdout_theta {sorted(bad)} outside valid range")
            if len(set(self.holdout_theta)) >= len(valid):
                raise ValueError("holdout_theta would leave nothing for training")
        return self

    @property
    def task_id(self) -> str:
        return f"sequence/{self.rule}"

    def _theta_range(self) -> list[int]:
        if self.rule == "arith":
            return list(range(1, self.modulus))
        if self.rule == "geom":
            return list(range(2, self.modulus))
        return []

    def variants(self) -> tuple[Variant, ...]:
        return ("standard", "theta") if self.holdout_theta else ("standard",)

    def sample(self, rng: np.random.Generator, variant: Variant) -> tuple[list[int], list[int]]:
        p, n = self.modulus, self.prompt_terms + self.predict_terms
        if variant == "theta" and not self.holdout_theta:
            raise ValueError(f"{self.task_id} has no held-out theta")
        if variant not in ("standard", "theta"):
            raise ValueError(f"{self.task_id} does not support variant {variant!r}")
        held = set(self.holdout_theta)
        pool = [t for t in self._theta_range() if (t in held) == (variant == "theta")]
        theta = int(pool[int(rng.integers(len(pool)))]) if pool else 0
        if self.rule == "arith":
            x0 = int(rng.integers(p))
            seq = [(x0 + t * theta) % p for t in range(n)]
        elif self.rule == "geom":
            x0 = int(rng.integers(1, p))
            seq = [(x0 * pow(theta, t, p)) % p for t in range(n)]
        else:
            seq = [int(rng.integers(p)), int(rng.integers(p))]
            while len(seq) < n:
                seq.append((seq[-1] + seq[-2]) % p)
        k = self.prompt_terms
        return [op_id(f"seq_{self.rule}"), *_syms(seq[:k])], [*_syms(seq[k:]), EOS]

    def solve(self, prompt: Sequence[int]) -> list[int]:
        p = self.modulus
        rule = op_name(prompt[0]).removeprefix("seq_")
        xs = _idx(prompt[1:])
        out: list[int] = []
        for _ in range(self.predict_terms):
            hist = xs + out
            if rule == "arith":
                nxt = (hist[-1] + (xs[1] - xs[0])) % p
            elif rule == "geom":
                nxt = (hist[-1] * xs[1] * pow(xs[0], -1, p)) % p
            else:
                nxt = (hist[-1] + hist[-2]) % p
            out.append(nxt)
        return [*_syms(out), EOS]

    def max_lengths(self) -> tuple[int, int]:
        return 1 + self.prompt_terms, self.predict_terms + 1


class InductionTask(StrictModel):
    """Infer a rule from in-context demonstrations, then apply it to a query.

    ``shift``: b = a + k (mod alphabet), theta = k; the query never appears among the
    demonstrations, so the rule has to be applied, not looked up. ``lookup``: b = f(a) for a
    random function f drawn per example; the query is one of the demonstrated inputs
    (associative recall).
    """

    family: Literal["induction"] = "induction"
    rule: Literal["shift", "lookup"]
    alphabet: int = Field(default=16, ge=3, le=N_SYMBOLS)
    n_demos: int = Field(default=4, ge=1)
    holdout_theta: tuple[int, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> InductionTask:
        if self.n_demos + 1 > self.alphabet:
            raise ValueError("n_demos + 1 must not exceed alphabet")
        if self.holdout_theta:
            if self.rule != "shift":
                raise ValueError("only the shift rule has a hidden parameter")
            valid = set(range(1, self.alphabet))
            if set(self.holdout_theta) - valid:
                raise ValueError("holdout_theta outside 1..alphabet-1")
            if len(set(self.holdout_theta)) >= len(valid):
                raise ValueError("holdout_theta would leave nothing for training")
        return self

    @property
    def task_id(self) -> str:
        return f"induction/{self.rule}"

    def variants(self) -> tuple[Variant, ...]:
        return ("standard", "theta") if self.holdout_theta else ("standard",)

    def sample(self, rng: np.random.Generator, variant: Variant) -> tuple[list[int], list[int]]:
        a = self.alphabet
        if variant not in self.variants():
            raise ValueError(f"{self.task_id} does not support variant {variant!r}")
        if self.rule == "shift":
            held = set(self.holdout_theta)
            pool = [k for k in range(1, a) if (k in held) == (variant == "theta")]
            k = int(pool[int(rng.integers(len(pool)))])
            xs = [int(v) for v in rng.choice(a, self.n_demos + 1, replace=False)]
            demos, q = xs[:-1], xs[-1]
            ys = [(x + k) % a for x in demos]
            answer = (q + k) % a
        else:
            f = rng.integers(0, a, a)
            demos = [int(v) for v in rng.choice(a, self.n_demos, replace=False)]
            ys = [int(f[x]) for x in demos]
            q = demos[int(rng.integers(self.n_demos))]
            answer = int(f[q])
        body = [t for x, y in zip(demos, ys, strict=True) for t in (sym_id(x), sym_id(y))]
        return [op_id(f"ind_{self.rule}"), *body, QRY, sym_id(q)], [sym_id(answer), EOS]

    def solve(self, prompt: Sequence[int]) -> list[int]:
        rule = op_name(prompt[0]).removeprefix("ind_")
        qpos = list(prompt).index(QRY)
        pairs = _idx(prompt[1:qpos])
        demos, ys = pairs[0::2], pairs[1::2]
        q = sym_index(prompt[qpos + 1])
        answer = (q + (ys[0] - demos[0])) % self.alphabet if rule == "shift" else ys[demos.index(q)]
        return [sym_id(answer), EOS]

    def max_lengths(self) -> tuple[int, int]:
        return 1 + 2 * self.n_demos + 2, 2


TaskSpec = Annotated[
    TransformTask | ComposeTask | SequenceTask | InductionTask, Field(discriminator="family")
]
