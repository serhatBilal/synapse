from pathlib import Path

import pytest
import torch
from torch import nn

from synapse.core.checkpoint import (
    CheckpointError,
    CheckpointIntegrityError,
    CheckpointManager,
    weights_digest,
)
from synapse.core.seeding import seed_everything


def _model(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 2))


def _train(model: nn.Module, opt: torch.optim.Optimizer, gen: torch.Generator, n: int) -> None:
    model.train()
    for _ in range(n):
        x = torch.randn(16, 4, generator=gen)
        loss = model(x).pow(2).mean()  # dropout consumes the global RNG
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_roundtrip(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path)
    m = _model(0)
    opt = torch.optim.Adam(m.parameters())
    _train(m, opt, torch.Generator().manual_seed(0), 3)
    manifest = mgr.save(m, step=3, optimizer=opt, extra_state={"k": 1}, config_hash="abc")
    m2 = _model(1)
    opt2 = torch.optim.Adam(m2.parameters())
    assert weights_digest(m2) != weights_digest(m)
    loaded, extra = mgr.load(m2, manifest.id, optimizer=opt2)
    assert weights_digest(m2) == weights_digest(m)
    assert extra == {"k": 1}
    assert loaded.config_hash == "abc"
    assert opt2.state_dict()["state"][0]["step"] == opt.state_dict()["state"][0]["step"]


def test_resume_is_bit_exact(tmp_path: Path) -> None:
    """N steps straight == k steps + save + fresh process state + load + (N-k) steps."""
    seed_everything(0)
    ref = _model(0)
    ref_opt = torch.optim.Adam(ref.parameters(), lr=1e-2)
    _train(ref, ref_opt, torch.Generator().manual_seed(9), 20)

    seed_everything(0)
    m = _model(0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(9)
    _train(m, opt, gen, 8)
    mgr = CheckpointManager(tmp_path)
    mgr.save(m, step=8, optimizer=opt, extra_state={"gen": gen.get_state()})

    seed_everything(999)  # scramble global RNG, as a new process would
    m2 = _model(5)
    opt2 = torch.optim.Adam(m2.parameters(), lr=1e-2)
    _, extra = mgr.load(m2, optimizer=opt2)
    gen2 = torch.Generator()
    gen2.set_state(extra["gen"])
    _train(m2, opt2, gen2, 12)
    assert weights_digest(m2) == weights_digest(ref)


def test_corruption_detected(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path)
    manifest = mgr.save(_model(), step=1)
    path = tmp_path / manifest.id / "model.safetensors"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(CheckpointIntegrityError):
        mgr.load(_model())


def test_latest_prune_and_pin(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path, keep_last=2)
    m = _model()
    mgr.save(m, step=1, pinned=True)
    for s in (2, 3, 4):
        mgr.save(m, step=s)
    assert [c.step for c in mgr.list()] == [1, 3, 4]
    latest = mgr.latest()
    assert latest is not None and latest.step == 4
    assert not list(tmp_path.glob(".tmp-*"))


def test_duplicate_and_missing(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path)
    mgr.save(_model(), step=1)
    with pytest.raises(CheckpointError):
        mgr.save(_model(), step=1)
    with pytest.raises(CheckpointError):
        mgr.load(_model(), "nope")
    with pytest.raises(CheckpointError):
        CheckpointManager(tmp_path / "empty").load(_model())


def test_partial_temp_dir_ignored(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path)
    (tmp_path / ".tmp-crashed").mkdir()
    (tmp_path / ".tmp-crashed" / "manifest.json").write_text("{}")
    assert mgr.latest() is None
