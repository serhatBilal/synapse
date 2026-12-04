"""Text interface between SYNAPSE tasks and a language model.

Tasks are token-id sequences (``synapse.tasks.vocab``); a language model reads and writes
text. The codec renders a prompt as one line and parses the model's continuation back into
task tokens, so model outputs are verified by the same reference solvers as every other
prediction. Rendering (``CODEC_VERSION``, part of every foundation experience's context)::

    transform   reverse: c a f b ->            b f a c
    compose     rotate1 caesar3: c a f ->      ...
    sequence    seq_arith: 3 7 11 15 19 ->     23 27 0      (symbols as numbers)
    induction   ind_shift: a>d b>e c>f ? g ->  j

String and induction symbols are letters (a..z then A..F for indices 26..31); sequence
symbols are their numeric values, because the sequence families are modular arithmetic.

Few-shot prompts put ``k`` solved demonstrations of the same task before the query, one per
line, under a fixed header. Demonstrations are drawn by the caller, from the train split only.
"""

from __future__ import annotations

from collections.abc import Sequence

from synapse.tasks.vocab import EOS, QRY, is_op, is_sym, op_name, sym_id, sym_index

CODEC_VERSION = "text/v1"
HEADER = "Each line applies the same rule. Complete the last line.\n"
LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEF"
_NUMERIC_FAMILIES = {"sequence"}


def _sym_text(token: int, family: str) -> str:
    i = sym_index(token)
    return str(i) if family in _NUMERIC_FAMILIES else LETTERS[i]


def _text_sym(text: str, family: str) -> int | None:
    if family in _NUMERIC_FAMILIES:
        if not text.isdigit():
            return None
        i = int(text)
    else:
        if len(text) != 1 or text not in LETTERS:
            return None
        i = LETTERS.index(text)
    try:
        return sym_id(i)
    except ValueError:
        return None


def render_input(prompt: Sequence[int], family: str) -> str:
    """``ops: symbols ->`` for one task prompt (no trailing space)."""
    ops = [op_name(t) for t in prompt if is_op(t)]
    body = [t for t in prompt if not is_op(t)]
    if family == "induction":
        qpos = body.index(QRY)
        pairs = body[:qpos]
        demo = " ".join(
            f"{_sym_text(a, family)}>{_sym_text(b, family)}"
            for a, b in zip(pairs[0::2], pairs[1::2], strict=True)
        )
        text = f"{demo} ? {_sym_text(body[qpos + 1], family)}"
    else:
        if not all(is_sym(t) for t in body):
            raise ValueError("unexpected non-symbol token in prompt")
        text = " ".join(_sym_text(t, family) for t in body)
    return f"{' '.join(ops)}: {text} ->"


def render_output(target: Sequence[int], family: str) -> str:
    """Target symbols (EOS dropped) as text."""
    return " ".join(_sym_text(t, family) for t in target if t != EOS)


def render_line(prompt: Sequence[int], target: Sequence[int], family: str) -> str:
    return f"{render_input(prompt, family)} {render_output(target, family)}"


def few_shot_prompt(
    query: Sequence[int],
    family: str,
    demos: Sequence[tuple[Sequence[int], Sequence[int]]],
) -> str:
    lines = [render_line(p, t, family) for p, t in demos]
    return HEADER + "".join(f"{line}\n" for line in lines) + render_input(query, family)


def parse_output(text: str, family: str) -> tuple[int, ...] | None:
    """The continuation's first line as task tokens ending in EOS; None if unparsable."""
    line = text.split("\n", 1)[0].strip()
    if not line:
        return None
    tokens = []
    for piece in line.split():
        tok = _text_sym(piece, family)
        if tok is None:
            return None
        tokens.append(tok)
    return (*tokens, EOS)
