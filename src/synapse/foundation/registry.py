"""Catalog of pretrained models and their local, integrity-checked copies.

Models are never downloaded implicitly. ``synapse fm download NAME`` is the only code path that
contacts the Hugging Face Hub; experiments load with ``local_files_only=True`` and fail with
instructions if the model is missing. Each catalog entry pins a commit (``revision``), so a
model name always means the same weights. After download, a manifest records the SHA-256 of
every file; the model's ``digest`` (a hash over those file hashes) identifies the base weights
in provenance.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

MANIFEST = "synapse_manifest.json"
ALLOW_PATTERNS = ("*.json", "*.safetensors", "*.txt", "*.model", "*.jinja")


class ModelNotAvailableError(RuntimeError):
    pass


class ModelIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    revision: str  # pinned commit
    license: str
    params_m: int  # parameter count in millions (from the model card)

    @property
    def short(self) -> str:
        return f"{self.repo_id}@{self.revision[:12]}"


CATALOG: dict[str, ModelSpec] = {
    s.name: s
    for s in (
        ModelSpec(
            "smollm2-135m",
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            "apache-2.0",
            135,
        ),
        ModelSpec(
            "smollm2-360m",
            "HuggingFaceTB/SmolLM2-360M-Instruct",
            "a10cc1512eabd3dde888204e902eca88bddb4951",
            "apache-2.0",
            362,
        ),
        ModelSpec(
            "qwen2.5-0.5b",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "7ae557604adf67be50417f59c2c2f167def9a775",
            "apache-2.0",
            494,
        ),
        ModelSpec(
            "qwen3-0.6b",
            "Qwen/Qwen3-0.6B",
            "c1899de289a04d12100db370d81485cdf75e47ca",
            "apache-2.0",
            596,
        ),
    )
}


@dataclass(frozen=True)
class ModelManifest:
    name: str
    repo_id: str
    revision: str
    files: dict[str, str]  # relative path -> sha256
    digest: str


def get_spec(name: str) -> ModelSpec:
    if name not in CATALOG:
        raise KeyError(f"unknown model {name!r}; catalog: {sorted(CATALOG)}")
    return CATALOG[name]


def models_root(root: Path | None = None) -> Path:
    return root or Path(os.environ.get("SYNAPSE_MODELS_DIR", "models"))


def local_dir(spec: ModelSpec, root: Path | None = None) -> Path:
    return models_root(root) / spec.name / spec.revision[:12]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_files(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): _sha256(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != MANIFEST and ".cache" not in p.parts
    }


def _digest(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def download(spec: ModelSpec, root: Path | None = None) -> ModelManifest:
    """Download the pinned revision and write its manifest. Explicit user action only."""
    from huggingface_hub import snapshot_download

    target = local_dir(spec, root)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=spec.repo_id,
        revision=spec.revision,
        local_dir=str(target),
        allow_patterns=list(ALLOW_PATTERNS),
    )
    files = _hash_files(target)
    manifest = ModelManifest(spec.name, spec.repo_id, spec.revision, files, _digest(files))
    (target / MANIFEST).write_text(json.dumps(asdict(manifest), indent=2))
    return manifest


def load_manifest(spec: ModelSpec, root: Path | None = None, verify: bool = True) -> ModelManifest:
    """The local copy's manifest; with ``verify``, every file is re-hashed first."""
    target = local_dir(spec, root)
    path = target / MANIFEST
    if not path.is_file():
        raise ModelNotAvailableError(
            f"model {spec.name!r} ({spec.short}) is not available in {target}. "
            f"Download it explicitly with: synapse fm download {spec.name}"
        )
    manifest = ModelManifest(**json.loads(path.read_text()))
    if manifest.revision != spec.revision:
        raise ModelIntegrityError(f"{target}: revision {manifest.revision} != {spec.revision}")
    if verify:
        actual = _hash_files(target)
        if actual != manifest.files:
            changed = sorted(set(actual.items()) ^ set(manifest.files.items()))
            raise ModelIntegrityError(f"{target}: files differ from manifest: {changed[:4]}")
    return manifest
