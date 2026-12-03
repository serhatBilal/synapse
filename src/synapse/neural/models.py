"""Neural Research Engine models.

All models implement ``target_logits(batch) -> [B, T, V]``: logits for every target position.
The evaluator and trainer use only this method, so they work with any architecture.

* ``MLPModel`` sees the whole (padded, fixed-length) prompt and predicts all target positions
  at once. No recurrence and no attention: the baseline for learning dynamics.
* ``TransformerLM`` is a small decoder-only Transformer trained with teacher forcing.
  Greedy decoding is exactly correct iff every teacher-forced argmax is correct (each greedy
  step then reproduces the teacher-forced prefix), so teacher-forced exact match equals
  greedy-decoding exact match. The evaluator relies on this and needs no generation loop.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Annotated, Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from synapse.core.config import StrictModel
from synapse.tasks.data import Batch
from synapse.tasks.vocab import PAD


class MLPConfig(StrictModel):
    kind: Literal["mlp"] = "mlp"
    d_embed: int = Field(default=32, gt=0)
    hidden: tuple[int, ...] = (256, 256)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    max_prompt_len: int = Field(default=16, gt=0)
    max_target_len: int = Field(default=16, gt=0)


class TransformerConfig(StrictModel):
    kind: Literal["transformer"] = "transformer"
    d_model: int = Field(default=128, gt=0)
    n_layers: int = Field(default=4, gt=0)
    n_heads: int = Field(default=4, gt=0)
    d_ff: int = Field(default=512, gt=0)
    max_seq_len: int = Field(default=64, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    tie_embeddings: bool = True


ModelConfig = Annotated[MLPConfig | TransformerConfig, Field(discriminator="kind")]


class SequenceModel(nn.Module, ABC):
    @abstractmethod
    def target_logits(self, batch: Batch) -> torch.Tensor:
        """Logits [B, T, V] for each target position of ``batch``."""

    @abstractmethod
    def check_fits(self, max_prompt_len: int, max_target_len: int) -> None:
        """Raise ValueError if examples of these lengths cannot be processed."""

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MLPModel(SequenceModel):
    def __init__(self, cfg: MLPConfig, vocab_size: int) -> None:
        super().__init__()
        self.cfg, self.vocab_size = cfg, vocab_size
        self.embed = nn.Embedding(vocab_size, cfg.d_embed)
        layers: list[nn.Module] = []
        width = cfg.max_prompt_len * cfg.d_embed
        for h in cfg.hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            width = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, cfg.max_target_len * vocab_size)

    def check_fits(self, max_prompt_len: int, max_target_len: int) -> None:
        if max_prompt_len > self.cfg.max_prompt_len or max_target_len > self.cfg.max_target_len:
            raise ValueError(
                f"MLP accepts prompt<={self.cfg.max_prompt_len}, target<={self.cfg.max_target_len}"
                f"; got {max_prompt_len}, {max_target_len}"
            )

    def target_logits(self, batch: Batch) -> torch.Tensor:
        b, p = batch.prompt.shape
        t = batch.target.shape[1]
        self.check_fits(p, t)
        prompt = F.pad(batch.prompt, (0, self.cfg.max_prompt_len - p), value=PAD)
        h = self.body(self.embed(prompt).flatten(1))
        logits: torch.Tensor = self.head(h).view(b, self.cfg.max_target_len, self.vocab_size)
        return logits[:, :t]


class _Block(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.n_heads, self.dropout = cfg.n_heads, cfg.dropout
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(), nn.Linear(cfg.d_ff, cfg.d_model)
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.n_heads, d // self.n_heads).unbind(2)
        att = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.drop(self.proj(att.transpose(1, 2).reshape(b, n, d)))
        out: torch.Tensor = x + self.drop(self.ff(self.ln2(x)))
        return out


class TransformerLM(SequenceModel):
    """Pre-LayerNorm decoder-only Transformer with learned absolute positions."""

    def __init__(self, cfg: TransformerConfig, vocab_size: int) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.cfg = cfg
        self.tok = nn.Embedding(vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(self._init)
        for block in self.blocks:  # GPT-2 style scaled init of residual projections
            assert isinstance(block, _Block)
            for lin in (block.proj, block.ff[2]):
                assert isinstance(lin, nn.Linear)
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
        if cfg.tie_embeddings:
            self.head.weight = self.tok.weight

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def check_fits(self, max_prompt_len: int, max_target_len: int) -> None:
        if max_prompt_len + max_target_len > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {max_prompt_len + max_target_len} exceeds "
                f"max_seq_len={self.cfg.max_seq_len}"
            )

    def hidden_states(self, seq: torch.Tensor) -> torch.Tensor:
        n = seq.shape[1]
        if n > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {n} exceeds max_seq_len={self.cfg.max_seq_len}")
        pos = torch.arange(n, device=seq.device)
        x = self.drop(self.tok(seq) + self.pos(pos))
        for block in self.blocks:
            x = block(x)
        out: torch.Tensor = self.ln_f(x)
        return out

    def target_logits(self, batch: Batch) -> torch.Tensor:
        h = self.hidden_states(batch.seq)
        idx = batch.tgt_pos.unsqueeze(-1).expand(-1, -1, h.shape[-1])
        logits: torch.Tensor = self.head(h.gather(1, idx))
        return logits


def build_model(cfg: MLPConfig | TransformerConfig, vocab_size: int) -> SequenceModel:
    if isinstance(cfg, MLPConfig):
        return MLPModel(cfg, vocab_size)
    return TransformerLM(cfg, vocab_size)
