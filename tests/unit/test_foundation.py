import os
from pathlib import Path

import numpy as np
import pytest
import torch

from foundation_helpers import TINY, install_tiny
from synapse.foundation import registry
from synapse.foundation.adaptation import (
    AdaptationConfig,
    TrainingExample,
    base_weights_digest,
    train_adapter,
)
from synapse.foundation.adapters import AdapterError, AdapterStore
from synapse.foundation.codec import few_shot_prompt, parse_output, render_input, render_line
from synapse.foundation.engine import FoundationModel
from synapse.foundation.lora import (
    LoRAConfig,
    adapters_disabled,
    inject_lora,
    load_lora_state_dict,
    lora_parameters,
    lora_state_dict,
    remove_lora,
)
from synapse.foundation.prompting import build_prompt, draw_demos, training_example
from synapse.tasks.data import assign_split, make_eval_set
from synapse.tasks.families import (
    ComposeTask,
    InductionTask,
    SequenceTask,
    TaskSpec,
    TransformTask,
)

CPU = torch.device("cpu")
SPECS: list[TaskSpec] = [
    TransformTask(op="reverse"),
    ComposeTask(outer="rotate1", inner="caesar3"),
    SequenceTask(rule="arith"),
    InductionTask(rule="shift"),
]


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("models")


@pytest.fixture
def fm(tiny_root: Path, monkeypatch: pytest.MonkeyPatch) -> FoundationModel:
    install_tiny(tiny_root, monkeypatch)
    return FoundationModel("tiny", device=CPU)


# ---------------------------------------------------------------- codec
@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_id)
def test_codec_round_trip(spec) -> None:  # type: ignore[no-untyped-def]
    for ex in make_eval_set(spec, "train", 20, 0):
        line = render_line(ex.prompt, ex.target, spec.family)
        prompt_part = render_input(ex.prompt, spec.family)
        assert line.startswith(prompt_part) and "\n" not in line
        assert parse_output(line[len(prompt_part) :] + "\nextra", spec.family) == ex.target


def test_codec_rendering_and_parse_failures() -> None:
    seq = make_eval_set(SequenceTask(rule="arith"), "train", 1, 0)[0]
    assert render_input(seq.prompt, "sequence").startswith("seq_arith: ")
    assert parse_output(" 3 x 5", "sequence") is None
    assert parse_output("   \n1 2", "transform") is None  # empty first line
    assert parse_output(" a bb", "transform") is None
    assert parse_output(" 99", "sequence") is None  # outside the symbol range
    text = few_shot_prompt(seq.prompt, "sequence", [(seq.prompt, seq.target)])
    assert text.count("\n") == 2 and text.endswith("->")


# ---------------------------------------------------------------- registry
def test_missing_model_is_never_downloaded(tmp_path: Path) -> None:
    with pytest.raises(registry.ModelNotAvailableError, match="synapse fm download"):
        registry.load_manifest(registry.get_spec("qwen2.5-0.5b"), tmp_path)


def test_tampered_model_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_tiny(tmp_path, monkeypatch)
    cfg = registry.local_dir(TINY, tmp_path) / "config.json"
    cfg.write_text(cfg.read_text() + " ")
    with pytest.raises(registry.ModelIntegrityError):
        registry.load_manifest(TINY, tmp_path)


def test_hub_kernels_disabled() -> None:
    import synapse.foundation.engine  # noqa: F401

    assert os.environ["USE_HUB_KERNELS"] == "NO"


# ---------------------------------------------------------------- LoRA
def test_lora_identity_switch_and_state() -> None:
    torch.manual_seed(0)
    net = torch.nn.Sequential()
    net.add_module("q_proj", torch.nn.Linear(8, 8))
    net.add_module("o_proj", torch.nn.Linear(8, 8))
    x = torch.randn(3, 8)
    ref = net(x)
    wrapped = inject_lora(net, LoRAConfig(r=2, target_modules=("q_proj",)))
    assert wrapped == ["q_proj"]
    assert torch.equal(net(x), ref)  # B = 0: a fresh adapter changes nothing
    with torch.no_grad():
        net.q_proj.lora_B.fill_(0.1)  # type: ignore[union-attr,operator]
    changed = net(x)
    assert not torch.allclose(changed, ref)
    with adapters_disabled(net):
        assert torch.equal(net(x), ref)
    assert torch.equal(net(x), changed)
    state = lora_state_dict(net)
    assert set(state) == {"q_proj.lora_A", "q_proj.lora_B"}
    with torch.no_grad():
        net.q_proj.lora_B.zero_()  # type: ignore[union-attr,operator]
    load_lora_state_dict(net, state)
    assert torch.equal(net(x), changed)
    with pytest.raises(ValueError):
        load_lora_state_dict(net, {"q_proj.lora_A": state["q_proj.lora_A"]})
    remove_lora(net)
    assert isinstance(net.q_proj, torch.nn.Linear) and torch.equal(net(x), ref)


# ---------------------------------------------------------------- engine
def test_engine_frozen_generation_and_identity(fm: FoundationModel) -> None:
    assert fm.parameter_counts()["trainable"] == 0
    a = fm.generate(["abc ->", "hello there ->"], max_new_tokens=6, batch_size=2)
    b = fm.generate(["abc ->", "hello there ->"], max_new_tokens=6, batch_size=2)
    assert [g.text for g in a] == [g.text for g in b]  # greedy is deterministic
    for g in a:
        assert 1 <= g.new_tokens <= 6 and "\n" not in g.text.rstrip("\n")
        assert g.confidence is not None and 0 < g.confidence <= 1
    base = fm.model_ref()
    assert base.kind == "foundation" and base.checkpoint_id == "base"
    assert base.weights_digest == fm.base_digest
    fm.attach_lora(LoRAConfig(r=2))
    with pytest.raises(RuntimeError, match="unsaved"):
        fm.model_ref()
    with adapters_disabled(fm.model):
        assert fm.model_ref() == base


def test_fit_prompt_drops_demonstrations(fm: FoundationModel) -> None:
    spec = SPECS[0]
    ex = make_eval_set(spec, "val", 1, 0)[0]
    tp = build_prompt(fm, spec, ex, "val", 3, 0, 0, 24)
    assert len(tp.demos) == 3
    fm.max_context = fm.n_tokens(tp.text) + 24 - 1  # one token short
    assert len(build_prompt(fm, spec, ex, "val", 3, 0, 0, 24).demos) == 2


def test_demonstrations_come_from_train_only(fm: FoundationModel) -> None:
    for spec in SPECS:
        for split in ("val", "test"):
            for i, ex in enumerate(make_eval_set(spec, split, 5, 1)):
                demos = draw_demos(spec, ex, 4, 1, f"{split}/{i}")
                assert all(assign_split(spec.task_id, d.prompt) == "train" for d in demos)
                assert ex.prompt not in {d.prompt for d in demos}
                tp = build_prompt(fm, spec, ex, split, 4, 1, i, 24)
                with pytest.raises(ValueError, match="train split"):
                    training_example(tp, spec)


# ---------------------------------------------------------------- adapters + adaptation
def _examples(fm: FoundationModel, n: int, rng: np.random.Generator) -> list[TrainingExample]:
    spec = SPECS[0]
    exs = make_eval_set(spec, "train", 4, 0)  # a fixed tiny set: training must fit it
    out = []
    for _ in range(n):
        i = int(rng.integers(len(exs)))
        out.append(training_example(build_prompt(fm, spec, exs[i], "train", 1, 0, i, 0), spec))
    return out


def test_controlled_adaptation_and_adapter_store(fm: FoundationModel, tmp_path: Path) -> None:
    fm.attach_lora(LoRAConfig(r=4, alpha=8, target_modules=("q_proj", "v_proj")))
    before = base_weights_digest(fm)
    cfg = AdaptationConfig(steps=60, batch_size=4, lr=1e-2, warmup_steps=0, log_every=20)
    res = train_adapter(fm, lambda n, r: _examples(fm, n, r), cfg, np.random.default_rng(0))
    assert res.base_unchanged and res.base_digest_before == before
    assert np.mean(res.losses[-10:]) < np.mean(res.losses[:10])
    assert res.trainable_params == sum(p.numel() for p in lora_parameters(fm.model))
    assert len(res.log) == 3

    store = AdapterStore(tmp_path / "adapters")
    m = store.save(fm, "t")
    ref = fm.model_ref()
    assert ref.checkpoint_id == f"adapter:{m.id}" and ref.weights_digest != fm.base_digest
    prompts = ["reverse: a b c ->"]
    adapted = fm.generate(prompts, 8)[0].text
    with torch.no_grad():
        for p in lora_parameters(fm.model):
            p.zero_()
    store.load(fm, m.id)
    assert fm.generate(prompts, 8)[0].text == adapted
    assert fm.model_ref() == ref

    (tmp_path / "adapters" / m.id / "adapter.safetensors").write_bytes(b"corrupt")
    with pytest.raises(AdapterError, match="hash"):
        store.load(fm, m.id)


def test_adapter_refuses_other_base(fm: FoundationModel, tmp_path: Path) -> None:
    fm.attach_lora(LoRAConfig(r=2))
    store = AdapterStore(tmp_path)
    m = store.save(fm, "x")
    fm.manifest = registry.ModelManifest("tiny", "r", "v", {}, "f" * 64)
    with pytest.raises(AdapterError, match="trained on base"):
        store.load(fm, m.id)


def test_only_adapter_parameters_may_train(fm: FoundationModel) -> None:
    fm.attach_lora(LoRAConfig(r=2))
    next(fm.model.parameters()).requires_grad_(True)
    with pytest.raises(RuntimeError, match="other than the adapter"):
        train_adapter(
            fm,
            lambda n, r: _examples(fm, n, r),
            AdaptationConfig(steps=1),
            np.random.default_rng(0),
        )


def test_greedy_loop_matches_reference_generate(fm: FoundationModel) -> None:
    """The KV-cache loop with left padding equals HF ``generate`` run one prompt at a time."""
    prompts = ["abc ->", "a much longer prompt here ->", "x"]
    ours = [g.text for g in fm.generate(prompts, max_new_tokens=8, batch_size=3)]
    for text, mine in zip(prompts, ours, strict=True):
        enc = fm.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        ref = fm.model.generate(
            **enc,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=sorted(fm._stop_ids()),
        )
        expected = fm.tokenizer.decode(
            ref[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
        )
        assert mine == expected
