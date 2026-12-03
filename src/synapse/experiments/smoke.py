"""Infrastructure smoke experiment: teacher-student linear regression with a small MLP.

This is not a research experiment. It exists to exercise the full runner path on real
training (seeding, named data streams, dropout RNG, checkpoints, resume, tracking) and is
used by the integration tests and ``synapse env-check``. It reports a trivial baseline
(predict zero) next to the model so "the loss went down" is measured, not assumed.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from pydantic import Field
from torch import nn

from synapse.core.checkpoint import weights_digest
from synapse.core.config import StrictModel
from synapse.core.seeding import torch_generator
from synapse.experiments.base import Experiment, RunContext, register_experiment


class SmokeParams(StrictModel):
    n_features: int = Field(default=16, gt=0)
    hidden: int = Field(default=64, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    steps: int = Field(default=200, gt=0)
    batch_size: int = Field(default=64, gt=0)
    lr: float = Field(default=1e-2, gt=0.0)
    noise_std: float = Field(default=0.1, ge=0.0)
    eval_size: int = Field(default=1024, gt=0)
    log_every: int = Field(default=10, gt=0)


@register_experiment("smoke_regression")
class SmokeRegression(Experiment):
    Params = SmokeParams

    def run(self, ctx: RunContext) -> dict[str, Any]:
        p = cast(SmokeParams, ctx.params)
        dev, dt = ctx.device, ctx.dtype

        # Data is generated on CPU from named streams, so it is identical across devices.
        w_true = torch.randn(
            p.n_features, 1, generator=torch_generator(ctx.seed, "data", "teacher")
        )
        x_eval = torch.randn(
            p.eval_size, p.n_features, generator=torch_generator(ctx.seed, "data", "eval")
        )
        y_eval = x_eval @ w_true
        train_gen = torch_generator(ctx.seed, "data", "train")

        model = nn.Sequential(
            nn.Linear(p.n_features, p.hidden),
            nn.ReLU(),
            nn.Dropout(p.dropout),
            nn.Linear(p.hidden, 1),
        ).to(device=dev, dtype=dt)
        opt = torch.optim.Adam(model.parameters(), lr=p.lr)

        start = 0
        if ctx.resumed and ctx.checkpoints.latest() is not None:
            manifest, extra = ctx.checkpoints.load(model, optimizer=opt)
            train_gen.set_state(extra["train_gen_state"])
            start = manifest.step
            ctx.logger.info("resumed from %s", manifest.id)

        every = ctx.config.checkpoint.every_n_steps
        loss_value = float("nan")
        model.train()
        for step in range(start + 1, p.steps + 1):
            x = torch.randn(p.batch_size, p.n_features, generator=train_gen)
            y = x @ w_true + p.noise_std * torch.randn(p.batch_size, 1, generator=train_gen)
            x, y = x.to(dev, dt), y.to(dev, dt)
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_value = loss.item()
            if step % p.log_every == 0:
                ctx.log_metrics({"train/loss": loss_value}, step)
            if every is not None and step % every == 0:
                ctx.save_checkpoint(
                    model,
                    step,
                    optimizer=opt,
                    extra_state={"train_gen_state": train_gen.get_state()},
                )

        model.eval()
        with torch.no_grad():
            pred = model(x_eval.to(dev, dt)).float().cpu()
        eval_mse = nn.functional.mse_loss(pred, y_eval).item()
        baseline_mse = y_eval.pow(2).mean().item()
        ctx.log_metrics({"eval/mse": eval_mse, "eval/baseline_mse": baseline_mse}, p.steps)
        return {
            "eval_mse": eval_mse,
            "baseline_mse": baseline_mse,
            "final_train_loss": loss_value,
            "weights_sha256": weights_digest(model),
        }
