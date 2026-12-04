"""Low-rank adapters (LoRA, Hu et al. 2021), implemented directly on ``nn.Linear``.

A wrapped layer computes ``W x + (alpha / r) * B A x`` with ``W`` frozen and only ``A``
(``r x in``) and ``B`` (``out x r``) trainable. ``B`` starts at zero, so a fresh adapter leaves
the model's function unchanged (tested). Adapter parameters are kept in fp32 whatever the base
precision. Adapters can be switched off in place (``adapters_disabled``), so the base and the
adapted model are compared without loading the base model twice.

Implemented here rather than through a library so that the parameter set, initialisation and
serialisation are explicit and testable; about a hundred lines.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from pydantic import Field
from torch import nn

from synapse.core.config import StrictModel


class LoRAConfig(StrictModel):
    r: int = Field(default=8, gt=0)
    alpha: float = Field(default=16.0, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, cfg: LoRAConfig) -> None:
        super().__init__()
        self.base = base
        self.scaling = cfg.alpha / cfg.r
        self.enabled = True
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(cfg.r, base.in_features, device=device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, cfg.r, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.base(x)
        if not self.enabled:
            return out
        h: torch.Tensor = self.dropout(x).to(self.lora_A.dtype) @ self.lora_A.T @ self.lora_B.T
        return out + (h * self.scaling).to(out.dtype)


def lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def inject_lora(model: nn.Module, cfg: LoRAConfig) -> list[str]:
    """Wrap every ``nn.Linear`` whose attribute name is in ``cfg.target_modules``."""
    if lora_modules(model):
        raise RuntimeError("model already has LoRA adapters; remove them first")
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in cfg.target_modules and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, cfg))
                wrapped.append(f"{name}.{child_name}" if name else child_name)
    if not wrapped:
        raise ValueError(f"no nn.Linear named {cfg.target_modules} found")
    return wrapped


def remove_lora(model: nn.Module) -> None:
    """Restore the original ``nn.Linear`` layers (adapter weights are discarded)."""
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.base)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        f"{n}.{p}": getattr(m, p).detach().cpu().clone().contiguous()
        for n, m in sorted(lora_modules(model).items())
        for p in ("lora_A", "lora_B")
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    mods = lora_modules(model)
    expected = {f"{n}.{p}" for n in mods for p in ("lora_A", "lora_B")}
    if set(state) != expected:
        diff = sorted(set(state) ^ expected)[:4]
        raise ValueError(f"adapter does not match the model's LoRA layers: {diff}")
    with torch.no_grad():
        for key, tensor in state.items():
            name, param = key.rsplit(".", 1)
            target = getattr(mods[name], param)
            if target.shape != tensor.shape:
                raise ValueError(f"{key}: shape {tuple(tensor.shape)} != {tuple(target.shape)}")
            target.copy_(tensor)


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for m in lora_modules(model).values() for p in (m.lora_A, m.lora_B)]


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in lora_modules(model).values():
        m.enabled = enabled


@contextmanager
def adapters_disabled(model: nn.Module) -> Iterator[None]:
    mods = lora_modules(model).values()
    states = [m.enabled for m in mods]
    set_lora_enabled(model, False)
    try:
        yield
    finally:
        for m, s in zip(mods, states, strict=True):
            m.enabled = s
