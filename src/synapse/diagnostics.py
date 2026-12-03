"""``synapse env-check``: a repeatable version of the Phase 0 environment assessment.

Checks are pass/fail where a wrong answer would invalidate experiments (GPU arch support,
determinism); benchmarks are informational.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from synapse.core.checkpoint import weights_digest
from synapse.core.device import resolve_device
from synapse.core.provenance import environment_fingerprint
from synapse.core.seeding import configure_determinism, seed_everything


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def _matmul_tflops(
    device: torch.device, dtype: torch.dtype, n: int = 2048, iters: int = 20
) -> float:
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn_like(a)
    for _ in range(5):
        a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 2 * n**3 / ((time.perf_counter() - t) / iters) / 1e12


def _determinism_probe(device: torch.device) -> str:
    """Train a tiny Transformer for a few steps; return the digest of the final weights."""
    seed_everything(0)
    layer = torch.nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True)
    model = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(1)
    for _ in range(5):
        x = torch.randn(16, 32, 64, generator=gen).to(device)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weights_digest(model)


def run_env_check(
    device_pref: str = "auto", out_dir: Path | None = Path("runs/env")
) -> tuple[bool, dict[str, Any]]:
    configure_determinism(True)
    device = resolve_device(device_pref)
    checks: list[Check] = []
    report: dict[str, Any] = {"timestamp": datetime.now(UTC).isoformat(), "device": str(device)}
    report["fingerprint"] = environment_fingerprint()

    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"sm_{major}{minor}"
        archs = torch.cuda.get_arch_list()
        checks.append(Check("gpu_arch_supported", arch in archs, f"{arch} in {archs}"))
        free, total = torch.cuda.mem_get_info(device)
        report["vram_free_mib"] = free // 2**20
        report["vram_total_mib"] = total // 2**20

    d1, d2 = _determinism_probe(device), _determinism_probe(device)
    checks.append(Check("deterministic_training", d1 == d2, f"{d1[:12]} vs {d2[:12]}"))

    bench: dict[str, float] = {}
    dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16}
    if device.type == "cuda":
        dtypes["fp16"] = torch.float16
    # CPU: small problem size. bf16 has no native support on this class of CPU (measured
    # ~190x slower than fp32), so a GPU-sized benchmark would take minutes.
    n, iters = (2048, 20) if device.type == "cuda" else (512, 5)
    for name, dt in dtypes.items():
        bench[name] = round(_matmul_tflops(device, dt, n=n, iters=iters), 3)
    report["matmul_tflops"] = bench
    report["matmul_size"] = n

    report["checks"] = [asdict(c) for c in checks]
    ok = all(c.passed for c in checks)
    report["passed"] = ok
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"env_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
        path.write_text(json.dumps(report, indent=2, default=str))
        report["report_path"] = str(path)
    return ok, report
