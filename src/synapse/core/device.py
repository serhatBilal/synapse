"""Device selection, CPU fallback, and GPU resource monitoring."""

from __future__ import annotations

import logging
import shutil
import subprocess

import torch
from torch import nn

log = logging.getLogger(__name__)

_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


class MemoryBudgetError(RuntimeError):
    pass


def resolve_device(preference: str) -> torch.device:
    """``auto`` -> CUDA if available, else CPU. ``cuda`` fails loudly when unavailable."""
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if preference == "cuda":
        raise RuntimeError("device=cuda requested but torch.cuda.is_available() is False")
    log.warning("CUDA unavailable; falling back to CPU")
    return torch.device("cpu")


def resolve_dtype(precision: str, device: torch.device) -> torch.dtype:
    if precision not in _DTYPES:
        raise ValueError(f"unknown precision {precision!r}")
    if precision == "fp16" and device.type == "cpu":
        raise ValueError("fp16 training on CPU is not supported; use fp32 or bf16")
    return _DTYPES[precision]


def param_state_bytes(model: nn.Module, optimizer_slots: int = 2) -> int:
    """Bytes for parameters + gradients + optimizer slots (Adam: 2). Excludes activations."""
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size() * (2 + optimizer_slots)
    return total


def check_memory_budget(
    required_bytes: int, device: torch.device, safety_fraction: float = 0.85
) -> None:
    """Raise before a job starts if it cannot fit into currently free device memory."""
    if device.type != "cuda":
        return
    free, _total = torch.cuda.mem_get_info(device)
    if required_bytes > safety_fraction * free:
        raise MemoryBudgetError(
            f"estimated {required_bytes / 2**20:.0f} MiB exceeds "
            f"{safety_fraction:.0%} of free VRAM ({free / 2**20:.0f} MiB)"
        )


_SMI_FIELDS = ("clocks.sm", "temperature.gpu", "power.draw", "utilization.gpu")


def _nvidia_smi_query() -> dict[str, float]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {}
    try:
        out = (
            subprocess.run(
                [exe, f"--query-gpu={','.join(_SMI_FIELDS)}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
            )
            .stdout.strip()
            .splitlines()[0]
        )
    except (subprocess.SubprocessError, OSError, IndexError):
        return {}
    result: dict[str, float] = {}
    for field, raw in zip(_SMI_FIELDS, out.split(","), strict=False):
        try:
            result[f"gpu.{field.replace('.', '_')}"] = float(raw.strip())
        except ValueError:
            continue  # e.g. "[N/A]" for power on some mobile GPUs
    return result


def gpu_snapshot(device: torch.device, query_driver: bool = True) -> dict[str, float]:
    """Memory (from torch) plus clock/temperature/power (from nvidia-smi, if present).

    Clocks and temperature are recorded because a 50 W laptop GPU throttles under sustained
    load; this makes throughput differences between runs explainable.
    """
    if device.type != "cuda":
        return {}
    mib = 2**20
    free, total = torch.cuda.mem_get_info(device)
    snap = {
        "gpu.mem_allocated_mib": torch.cuda.memory_allocated(device) / mib,
        "gpu.mem_reserved_mib": torch.cuda.memory_reserved(device) / mib,
        "gpu.mem_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / mib,
        "gpu.mem_free_mib": free / mib,
        "gpu.mem_total_mib": total / mib,
    }
    if query_driver:
        snap.update(_nvidia_smi_query())
    return snap
