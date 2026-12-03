"""The single token vocabulary shared by all task families and models.

The vocabulary is fixed (not built per experiment), so a token id means the same thing in every
dataset and checkpoint. Any change must bump ``VOCAB_VERSION``: it is part of every dataset
digest.
"""

from __future__ import annotations

from collections.abc import Sequence

VOCAB_VERSION = "v1"

SPECIALS = ("<pad>", "<sep>", "<eos>", "<qry>")
OPS = (
    # string transformations (transform / compose families)
    "reverse",
    "rotate1",
    "rotate2",
    "caesar3",
    "sort",
    "swap_pairs",
    # sequence reasoning
    "seq_arith",
    "seq_geom",
    "seq_fib",
    # in-context rule induction
    "ind_shift",
    "ind_lookup",
)
N_SYMBOLS = 32

PAD, SEP, EOS, QRY = range(len(SPECIALS))
_OP_BASE = len(SPECIALS)
_SYM_BASE = _OP_BASE + len(OPS)
VOCAB_SIZE = _SYM_BASE + N_SYMBOLS

TOKENS: tuple[str, ...] = (
    SPECIALS + tuple(f"<{op}>" for op in OPS) + tuple(f"s{i}" for i in range(N_SYMBOLS))
)


def op_id(name: str) -> int:
    return _OP_BASE + OPS.index(name)


def op_name(token: int) -> str:
    if not is_op(token):
        raise ValueError(f"token {token} is not an op")
    return OPS[token - _OP_BASE]


def is_op(token: int) -> bool:
    return _OP_BASE <= token < _SYM_BASE


def sym_id(index: int) -> int:
    if not 0 <= index < N_SYMBOLS:
        raise ValueError(f"symbol index {index} out of range")
    return _SYM_BASE + index


def sym_index(token: int) -> int:
    if not is_sym(token):
        raise ValueError(f"token {token} is not a symbol")
    return token - _SYM_BASE


def is_sym(token: int) -> bool:
    return _SYM_BASE <= token < VOCAB_SIZE


def decode(tokens: Sequence[int]) -> str:
    return " ".join(TOKENS[t] for t in tokens)
