import pytest
import torch

from synapse.core.checkpoint import weights_digest
from synapse.core.seeding import configure_determinism, seed_everything
from synapse.evaluation.evaluator import EvalSet, evaluate
from synapse.neural.models import MLPConfig, TransformerConfig, build_model
from synapse.neural.training import (
    OptimConfig,
    ScheduleConfig,
    build_optimizer,
    build_scheduler,
    masked_cross_entropy,
    train_step,
)
from synapse.tasks.data import TaskStream, collate
from synapse.tasks.families import SequenceTask, TransformTask
from synapse.tasks.vocab import VOCAB_SIZE

TINY_TF = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, max_seq_len=32)
TINY_MLP = MLPConfig(d_embed=8, hidden=(64,), max_prompt_len=13, max_target_len=13)


@pytest.mark.parametrize("cfg", [TINY_TF, TINY_MLP], ids=["transformer", "mlp"])
def test_shapes(cfg: TransformerConfig | MLPConfig) -> None:
    model = build_model(cfg, VOCAB_SIZE)
    batch = collate(TaskStream([TransformTask(op="reverse")], 0).sample(8))
    out = model.target_logits(batch)
    assert out.shape == (*batch.target.shape, VOCAB_SIZE)


def test_transformer_is_causal() -> None:
    """Logits for target[j] must not depend on target[j] or later tokens."""
    model = build_model(TINY_TF, VOCAB_SIZE).eval()
    batch = collate(TaskStream([TransformTask(op="reverse")], 0).sample(4))
    base = model.target_logits(batch)
    corrupted = collate(TaskStream([TransformTask(op="reverse")], 0).sample(4))
    corrupted.seq[:, -1] = 5  # change the last input position only
    out = model.target_logits(corrupted)
    lengths = batch.target_mask.sum(1)
    for i in range(4):
        j_last_real = int(lengths[i]) - 1
        pos_last = int(batch.tgt_pos[i, j_last_real])
        if pos_last < batch.seq.shape[1] - 1:  # padded row: last column is padding
            assert torch.allclose(base[i], out[i], atol=1e-6)
        else:
            assert torch.allclose(base[i, :j_last_real], out[i, :j_last_real], atol=1e-6)


def test_length_limits() -> None:
    mlp = build_model(MLPConfig(max_prompt_len=4, max_target_len=4), VOCAB_SIZE)
    with pytest.raises(ValueError):
        mlp.check_fits(9, 9)
    tf = build_model(TransformerConfig(max_seq_len=8), VOCAB_SIZE)
    with pytest.raises(ValueError):
        tf.check_fits(5, 5)
    with pytest.raises(ValueError):
        build_model(TransformerConfig(d_model=30, n_heads=4), VOCAB_SIZE)


def test_masked_cross_entropy_ignores_padding() -> None:
    logits = torch.zeros(1, 3, 5)
    logits[0, 2] = torch.tensor([0, 0, 0, 0, 100.0])  # padding position, wildly wrong
    target = torch.tensor([[1, 1, 0]])
    mask = torch.tensor([[True, True, False]])
    assert masked_cross_entropy(logits, target, mask).item() == pytest.approx(
        torch.log(torch.tensor(5.0)).item()
    )


@pytest.mark.parametrize("cfg", [TINY_TF, TINY_MLP], ids=["transformer", "mlp"])
def test_overfits_single_batch(cfg: TransformerConfig | MLPConfig) -> None:
    seed_everything(0)
    model = build_model(cfg, VOCAB_SIZE)
    examples = TaskStream([TransformTask(op="sort")], 0).sample(16)
    batch = collate(examples)
    opt = build_optimizer(OptimConfig(lr=3e-3), model.parameters())
    for _ in range(400):
        stats = train_step(model, batch, opt, grad_clip=1.0)
    assert stats["loss"] < 0.05
    assert evaluate(model, EvalSet("b", examples, torch.device("cpu"))).exact_match == 1.0


def test_cosine_schedule() -> None:
    p = torch.nn.Parameter(torch.zeros(1))
    opt = build_optimizer(OptimConfig(lr=1.0), [p])
    sched = build_scheduler(
        ScheduleConfig(name="cosine", warmup_steps=10, min_lr_ratio=0.1), opt, 110
    )
    lrs = []
    for _ in range(110):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(0.1, abs=1e-3)


@pytest.mark.gpu
def test_transformer_training_deterministic_on_gpu() -> None:
    configure_determinism(True)
    dev = torch.device("cuda")
    digests = []
    for _ in range(2):
        seed_everything(1)
        model = build_model(TINY_TF.model_copy(update={"dropout": 0.1}), VOCAB_SIZE).to(dev)
        opt = build_optimizer(OptimConfig(), model.parameters())
        stream = TaskStream([SequenceTask(rule="arith")], 1)
        for _ in range(10):
            train_step(model, collate(stream.sample(32)).to(dev), opt, grad_clip=1.0)
        digests.append(weights_digest(model))
    assert digests[0] == digests[1]
