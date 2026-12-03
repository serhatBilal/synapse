"""Atomic, integrity-checked checkpoints with lineage.

Layout of one checkpoint (a directory named by its id)::

    <root>/<id>/model.safetensors   model weights (no pickle)
    <root>/<id>/state.pt            optimizer, scheduler, RNG states, extra state
                                    (loaded with ``weights_only=True``)
    <root>/<id>/manifest.json       step, parent, config hash, git commit, SHA-256 per file

Writes go to a temporary directory that is renamed into place, so an interrupted save never
leaves a partial checkpoint that looks valid. ``parent_id`` records lineage, which later
phases need for rollback and consolidation.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_model, save_model
from torch import nn

from synapse.core.seeding import capture_rng_state, restore_rng_state

MANIFEST = "manifest.json"
MODEL_FILE = "model.safetensors"
STATE_FILE = "state.pt"


class CheckpointError(RuntimeError):
    pass


class CheckpointIntegrityError(CheckpointError):
    pass


@dataclass(frozen=True)
class CheckpointManifest:
    id: str
    step: int
    created_at: str
    files: dict[str, str]  # filename -> sha256
    parent_id: str | None = None
    config_hash: str | None = None
    git_commit: str | None = None
    pinned: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def weights_digest(model: nn.Module) -> str:
    """SHA-256 over all state_dict tensors (sorted keys). Equal digests == bit-identical weights."""
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class CheckpointManager:
    def __init__(self, root: Path, keep_last: int | None = None) -> None:
        self.root = root
        self.keep_last = keep_last
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ save
    def save(
        self,
        model: nn.Module,
        *,
        step: int,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        extra_state: dict[str, Any] | None = None,
        name: str | None = None,
        parent_id: str | None = None,
        config_hash: str | None = None,
        git_commit: str | None = None,
        pinned: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointManifest:
        ckpt_id = f"{name}-step_{step:08d}" if name else f"step_{step:08d}"
        final = self.root / ckpt_id
        if final.exists():
            raise CheckpointError(f"checkpoint {ckpt_id} already exists")
        tmp = self.root / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            save_model(model, str(tmp / MODEL_FILE))
            torch.save(
                {
                    "optimizer": optimizer.state_dict() if optimizer else None,
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "rng": capture_rng_state(),
                    "extra": extra_state or {},
                },
                tmp / STATE_FILE,
            )
            manifest = CheckpointManifest(
                id=ckpt_id,
                step=step,
                created_at=datetime.now(UTC).isoformat(),
                files={f: _sha256(tmp / f) for f in (MODEL_FILE, STATE_FILE)},
                parent_id=parent_id,
                config_hash=config_hash,
                git_commit=git_commit,
                pinned=pinned,
                metadata=metadata or {},
            )
            (tmp / MANIFEST).write_text(json.dumps(asdict(manifest), indent=2))
            for f in (MODEL_FILE, STATE_FILE, MANIFEST):
                with (tmp / f).open("rb") as fh:
                    os.fsync(fh.fileno())
            os.replace(tmp, final)
            _fsync_dir(self.root)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self._prune()
        return manifest

    # ------------------------------------------------------------------ query
    def list(self) -> list[CheckpointManifest]:
        """Valid-looking checkpoints, ordered by step (temporary directories are ignored)."""
        manifests = []
        for d in self.root.iterdir():
            if d.is_dir() and not d.name.startswith(".") and (d / MANIFEST).is_file():
                manifests.append(self._read_manifest(d))
        return sorted(manifests, key=lambda m: (m.step, m.created_at))

    def latest(self) -> CheckpointManifest | None:
        items = self.list()
        return items[-1] if items else None

    def get(self, ckpt_id: str) -> CheckpointManifest:
        d = self.root / ckpt_id
        if not (d / MANIFEST).is_file():
            raise CheckpointError(f"no checkpoint {ckpt_id!r} in {self.root}")
        return self._read_manifest(d)

    def verify(self, ckpt_id: str) -> CheckpointManifest:
        manifest = self.get(ckpt_id)
        for fname, expected in manifest.files.items():
            path = self.root / ckpt_id / fname
            if not path.is_file():
                raise CheckpointIntegrityError(f"{ckpt_id}: missing {fname}")
            if _sha256(path) != expected:
                raise CheckpointIntegrityError(f"{ckpt_id}: hash mismatch for {fname}")
        return manifest

    # ------------------------------------------------------------------ load
    def load(
        self,
        model: nn.Module,
        ckpt_id: str | None = None,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        restore_rng: bool = True,
        verify: bool = True,
    ) -> tuple[CheckpointManifest, dict[str, Any]]:
        """Load into ``model`` (and optimizer/scheduler). Returns (manifest, extra_state)."""
        if ckpt_id is None:
            latest = self.latest()
            if latest is None:
                raise CheckpointError(f"no checkpoints in {self.root}")
            ckpt_id = latest.id
        manifest = self.verify(ckpt_id) if verify else self.get(ckpt_id)
        d = self.root / ckpt_id
        device = next(model.parameters()).device
        missing, unexpected = load_model(
            model, str(d / MODEL_FILE), strict=True, device=str(device)
        )
        if missing or unexpected:  # strict=True raises already; kept as a guard
            raise CheckpointError(f"state mismatch: missing={missing} unexpected={unexpected}")
        state = torch.load(d / STATE_FILE, map_location="cpu", weights_only=True)
        if optimizer is not None:
            if state["optimizer"] is None:
                raise CheckpointError(f"{ckpt_id} has no optimizer state")
            optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            if state["scheduler"] is None:
                raise CheckpointError(f"{ckpt_id} has no scheduler state")
            scheduler.load_state_dict(state["scheduler"])
        if restore_rng:
            restore_rng_state(state["rng"])
        return manifest, dict(state["extra"])

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _read_manifest(d: Path) -> CheckpointManifest:
        return CheckpointManifest(**json.loads((d / MANIFEST).read_text()))

    def _prune(self) -> None:
        if self.keep_last is None:
            return
        unpinned = [m for m in self.list() if not m.pinned]
        for m in unpinned[: max(0, len(unpinned) - self.keep_last)]:
            shutil.rmtree(self.root / m.id)
