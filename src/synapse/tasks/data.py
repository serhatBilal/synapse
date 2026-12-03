"""Splits, evaluation sets, training streams, and batching.

**Leakage prevention by construction.** A ``standard`` example is assigned to train, val or
test by a SHA-256 hash of ``(task_id, prompt)``, never by sampling order. A prompt therefore
belongs to exactly one split for every seed, every run and every consumer (training stream,
replay buffer, skill extraction later). ``test_length`` and ``test_theta`` come from input
regions the training distribution never produces.

**Batch layout** (shared by all models)::

    prompt     [B, P]  right-padded prompt tokens
    target     [B, T]  right-padded target tokens (ending with EOS)
    target_mask[B, T]  True on real target tokens
    seq        [B, L]  prompt + SEP + target[:-1]  (teacher-forced decoder input)
    tgt_pos    [B, T]  position in ``seq`` whose next-token prediction is target[j]

With causal attention and right padding, padding never influences real positions, so no
attention mask is needed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import torch

from synapse.core.seeding import numpy_generator
from synapse.tasks.families import TaskSpec, Variant
from synapse.tasks.vocab import PAD, SEP, VOCAB_VERSION

SplitName = Literal["train", "val", "test", "test_length", "test_theta"]
ALL_SPLITS: tuple[SplitName, ...] = get_args(SplitName)
SPLIT_VARIANT: dict[SplitName, Variant] = {
    "train": "standard",
    "val": "standard",
    "test": "standard",
    "test_length": "length",
    "test_theta": "theta",
}
# Per-mille boundaries of the hash split: [0, 800) train, [800, 900) val, [900, 1000) test.
_TRAIN_END, _VAL_END = 800, 900


@dataclass(frozen=True, slots=True)
class Example:
    task_id: str
    prompt: tuple[int, ...]
    target: tuple[int, ...]


def assign_split(task_id: str, prompt: Sequence[int]) -> SplitName:
    digest = hashlib.sha256(f"{task_id}|{','.join(map(str, prompt))}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "little") % 1000
    if bucket < _TRAIN_END:
        return "train"
    return "val" if bucket < _VAL_END else "test"


def supported_splits(spec: TaskSpec) -> tuple[SplitName, ...]:
    variants = spec.variants()
    return tuple(s for s in ALL_SPLITS if SPLIT_VARIANT[s] in variants)


def sample_example(
    spec: TaskSpec, split: SplitName, rng: np.random.Generator, max_tries: int = 10_000
) -> Example:
    variant = SPLIT_VARIANT[split]
    if variant not in spec.variants():
        raise ValueError(f"{spec.task_id} does not support split {split!r}")
    for _ in range(max_tries):
        prompt, target = spec.sample(rng, variant)
        if variant != "standard" or assign_split(spec.task_id, prompt) == split:
            return Example(spec.task_id, tuple(prompt), tuple(target))
    raise RuntimeError(f"could not sample a {split} example for {spec.task_id}")


def make_eval_set(spec: TaskSpec, split: SplitName, n: int, seed: int) -> list[Example]:
    """Up to ``n`` *distinct* examples of one split. Returns fewer if the space is exhausted."""
    rng = numpy_generator(seed, "eval", spec.task_id, split)
    seen: set[tuple[int, ...]] = set()
    out: list[Example] = []
    tries = 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        ex = sample_example(spec, split, rng)
        if ex.prompt not in seen:
            seen.add(ex.prompt)
            out.append(ex)
    return out


def dataset_digest(examples: Sequence[Example]) -> str:
    h = hashlib.sha256(VOCAB_VERSION.encode())
    for ex in examples:
        h.update(f"{ex.task_id}|{ex.prompt}|{ex.target};".encode())
    return h.hexdigest()


class TaskStream:
    """Endless stream of *training-split* examples from a uniform mixture of tasks."""

    def __init__(self, specs: Sequence[TaskSpec], seed: int, name: str = "train") -> None:
        if not specs:
            raise ValueError("TaskStream needs at least one task")
        self.specs = list(specs)
        self.rng = numpy_generator(seed, "stream", name)

    def sample(self, n: int) -> list[Example]:
        idx = self.rng.integers(len(self.specs), size=n)
        return [sample_example(self.specs[int(i)], "train", self.rng) for i in idx]

    def get_state(self) -> str:
        return json.dumps(self.rng.bit_generator.state)

    def set_state(self, state: str) -> None:
        self.rng.bit_generator.state = json.loads(state)


@dataclass
class Batch:
    prompt: torch.Tensor
    target: torch.Tensor
    target_mask: torch.Tensor
    seq: torch.Tensor
    tgt_pos: torch.Tensor
    task_ids: tuple[str, ...]

    def __len__(self) -> int:
        return int(self.prompt.shape[0])

    def to(self, device: torch.device) -> Batch:
        return Batch(
            self.prompt.to(device, non_blocking=True),
            self.target.to(device, non_blocking=True),
            self.target_mask.to(device, non_blocking=True),
            self.seq.to(device, non_blocking=True),
            self.tgt_pos.to(device, non_blocking=True),
            self.task_ids,
        )


def collate(examples: Sequence[Example]) -> Batch:
    b = len(examples)
    p = max(len(e.prompt) for e in examples)
    t = max(len(e.target) for e in examples)
    seq_len = max(len(e.prompt) + len(e.target) for e in examples)
    prompt = np.full((b, p), PAD, dtype=np.int64)
    target = np.full((b, t), PAD, dtype=np.int64)
    mask = np.zeros((b, t), dtype=bool)
    seq = np.full((b, seq_len), PAD, dtype=np.int64)
    tgt_pos = np.zeros((b, t), dtype=np.int64)
    for i, e in enumerate(examples):
        lp, lt = len(e.prompt), len(e.target)
        prompt[i, :lp] = e.prompt
        target[i, :lt] = e.target
        mask[i, :lt] = True
        row = (*e.prompt, SEP, *e.target[:-1])
        seq[i, : len(row)] = row
        tgt_pos[i, :lt] = np.arange(lp, lp + lt)
    return Batch(
        torch.from_numpy(prompt),
        torch.from_numpy(target),
        torch.from_numpy(mask),
        torch.from_numpy(seq),
        torch.from_numpy(tgt_pos),
        tuple(e.task_id for e in examples),
    )
