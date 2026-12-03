"""Provenance: which code, environment and hardware produced a result."""

from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class GitState:
    available: bool
    commit: str | None = None
    branch: str | None = None
    dirty: bool = False
    diff: str | None = None  # `git diff HEAD` plus untracked file list, when dirty

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("diff")
        d["diff_sha256"] = hashlib.sha256(self.diff.encode()).hexdigest() if self.diff else None
        return d


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
    ).stdout


def find_repo_root(start: Path | None = None) -> Path | None:
    try:
        return Path(_git(["rev-parse", "--show-toplevel"], start or Path.cwd()).strip())
    except (subprocess.SubprocessError, OSError):
        return None


def git_state(cwd: Path | None = None) -> GitState:
    root = find_repo_root(cwd)
    if root is None:
        return GitState(available=False)
    try:
        commit = _git(["rev-parse", "HEAD"], root).strip()
    except subprocess.CalledProcessError:
        commit = None  # repository without commits
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root).strip() if commit else None
    status = _git(["status", "--porcelain"], root)
    dirty = bool(status.strip())
    diff = None
    if dirty:
        tracked = _git(["diff", "HEAD"], root) if commit else ""
        untracked = _git(["ls-files", "--others", "--exclude-standard"], root)
        diff = tracked + ("\n# untracked files:\n" + untracked if untracked else "")
    return GitState(available=True, commit=commit, branch=branch, dirty=dirty, diff=diff)


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _driver_version() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout
        return out.strip().splitlines()[0]
    except (subprocess.SubprocessError, OSError, IndexError):
        return None


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_fingerprint(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or find_repo_root()
    fp: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            n: _pkg_version(n)
            for n in ("synapse", "torch", "numpy", "pydantic", "safetensors", "mlflow", "scipy")
        },
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "uv_lock_sha256": _file_sha256(root / "uv.lock") if root else None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        fp["gpu"] = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_mib": props.total_memory // 2**20,
            "multiprocessors": props.multi_processor_count,
            "driver": _driver_version(),
            "torch_arch_list": torch.cuda.get_arch_list(),
        }
    return fp
