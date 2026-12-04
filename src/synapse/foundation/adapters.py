"""Adapter checkpoints: atomic, integrity-checked, bound to their base model.

Layout of one adapter (directory named by its id)::

    <root>/<id>/adapter.safetensors   LoRA tensors only (the base model is never copied)
    <root>/<id>/manifest.json         base model + digest, LoRA config, parent, SHA-256

Loading refuses an adapter whose recorded base digest differs from the loaded base model, or
whose file hash differs from the manifest. ``parent_id`` records lineage (an adapter trained
further from another), which the Learning Controller needs for rollback.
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
from safetensors.torch import load_file, save_file

from synapse.foundation.engine import AdapterInfo, FoundationModel
from synapse.foundation.lora import LoRAConfig, inject_lora, load_lora_state_dict, lora_state_dict

ADAPTER_FILE = "adapter.safetensors"
MANIFEST = "manifest.json"


class AdapterError(RuntimeError):
    pass


@dataclass(frozen=True)
class AdapterManifest:
    id: str
    created_at: str
    base_model: str  # repo@revision
    base_digest: str
    lora: dict[str, Any]
    sha256: str  # of adapter.safetensors
    digest: str  # of the tensors (content identity, independent of file metadata)
    parent_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def tensor_digest(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode())
        h.update(state[key].contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AdapterStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        fm: FoundationModel,
        name: str,
        *,
        parent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AdapterManifest:
        if fm.lora_config is None:
            raise AdapterError("the model has no LoRA adapter to save")
        state = lora_state_dict(fm.model)
        digest = tensor_digest(state)
        adapter_id = f"{name}-{digest[:12]}"
        final = self.root / adapter_id
        if final.exists():
            raise AdapterError(f"adapter {adapter_id} already exists")
        tmp = self.root / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            save_file(state, str(tmp / ADAPTER_FILE))
            manifest = AdapterManifest(
                id=adapter_id,
                created_at=datetime.now(UTC).isoformat(),
                base_model=fm.spec.short,
                base_digest=fm.base_digest,
                lora=fm.lora_config.model_dump(mode="json"),
                sha256=_sha256(tmp / ADAPTER_FILE),
                digest=digest,
                parent_id=parent_id,
                metadata=metadata or {},
            )
            (tmp / MANIFEST).write_text(json.dumps(asdict(manifest), indent=2))
            for f in (ADAPTER_FILE, MANIFEST):
                with (tmp / f).open("rb") as fh:
                    os.fsync(fh.fileno())
            os.replace(tmp, final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        fm.adapter = AdapterInfo(adapter_id, digest)
        return manifest

    def get(self, adapter_id: str) -> AdapterManifest:
        path = self.root / adapter_id / MANIFEST
        if not path.is_file():
            raise AdapterError(f"no adapter {adapter_id!r} in {self.root}")
        return AdapterManifest(**json.loads(path.read_text()))

    def list(self) -> list[AdapterManifest]:
        return sorted(
            (self.get(d.name) for d in self.root.iterdir() if (d / MANIFEST).is_file()),
            key=lambda m: m.created_at,
        )

    def load(self, fm: FoundationModel, adapter_id: str) -> AdapterManifest:
        """Attach (if needed) and load an adapter into ``fm`` after integrity checks."""
        manifest = self.get(adapter_id)
        if manifest.base_digest != fm.base_digest:
            raise AdapterError(
                f"adapter {adapter_id} was trained on base {manifest.base_digest[:12]}, "
                f"loaded base is {fm.base_digest[:12]}"
            )
        path = self.root / adapter_id / ADAPTER_FILE
        if _sha256(path) != manifest.sha256:
            raise AdapterError(f"adapter {adapter_id}: file hash mismatch")
        state = load_file(str(path))
        if tensor_digest(state) != manifest.digest:
            raise AdapterError(f"adapter {adapter_id}: tensor digest mismatch")
        cfg = LoRAConfig.model_validate(manifest.lora)
        if fm.lora_config is None:
            inject_lora(fm.model, cfg)
            fm.lora_config = cfg
        elif fm.lora_config != cfg:
            raise AdapterError("loaded model has LoRA layers with a different configuration")
        load_lora_state_dict(fm.model, state)
        fm.adapter = AdapterInfo(adapter_id, manifest.digest)
        return manifest
