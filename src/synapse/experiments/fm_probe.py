"""Foundation-model selection probe (spec section 11: selection must be based on actual VRAM
consumption and compatibility tests).

For every candidate model and precision, sequentially (one model in memory at a time):

1. load from the verified local copy; record load time and resident memory;
2. **compatibility**: logits finite; for fp16/bf16, greedy outputs compared with fp32 on the
   same prompts (agreement rate);
3. **capability**: few-shot exact match on val-split examples of each task (base model, no
   adaptation), output parse rate, generation throughput;
4. **long-context memory**: peak memory of a generation from a ``long_prompt_tokens`` prompt;
5. **adaptation memory**: attach LoRA and run a few training steps on train-split prompts;
   record the preflight peak, the training peak and the time per step.

Nothing is recorded into a knowledge store: this is a measurement of the hardware fit, not
an experience-producing run.
"""

from __future__ import annotations

import gc
import time
from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field

from synapse.core.config import StrictModel
from synapse.core.seeding import numpy_generator
from synapse.evaluation.metrics import wilson_interval
from synapse.experiments.base import Experiment, RunContext, register_experiment
from synapse.experiments.common import check_unique_ids
from synapse.foundation.adaptation import (
    AdaptationConfig,
    InsufficientMemoryError,
    TrainingExample,
    train_adapter,
)
from synapse.foundation.engine import FoundationModel
from synapse.foundation.lora import LoRAConfig
from synapse.foundation.prompting import answer, build_prompt, training_example
from synapse.tasks.data import make_eval_set, sample_example
from synapse.tasks.families import TaskSpec

Precision = Literal["fp32", "fp16", "bf16"]


class ProbeParams(StrictModel):
    candidates: list[str] = Field(min_length=1)
    precisions: tuple[Precision, ...] = ("fp32", "fp16")
    tasks: list[TaskSpec] = Field(min_length=1)
    eval_size: int = Field(default=50, gt=0)
    shots: int = Field(default=3, ge=0)
    max_new_tokens: int = Field(default=24, gt=0)
    batch_size: int = Field(default=16, gt=0)
    long_prompt_tokens: int = Field(default=1024, gt=0)
    long_prompt_batch: int = Field(default=4, gt=0)
    lora: LoRAConfig = LoRAConfig()
    adaptation: AdaptationConfig = AdaptationConfig(steps=5, batch_size=8, warmup_steps=0)


def _mib(device: torch.device, peak: bool = False) -> float | None:
    if device.type != "cuda":
        return None
    f = torch.cuda.max_memory_allocated if peak else torch.cuda.memory_allocated
    return round(f(device) / 2**20, 1)


@register_experiment("fm_probe")
class FMProbe(Experiment):
    Params = ProbeParams

    def run(self, ctx: RunContext) -> dict[str, Any]:
        p: ProbeParams = ctx.params  # type: ignore[assignment]
        check_unique_ids(p.tasks)
        results: dict[str, Any] = {}
        for name in p.candidates:
            texts: dict[str, list[str]] = {}
            for precision in map(str, p.precisions):
                key = f"{name}/{precision}"
                ctx.logger.info("probing %s", key)
                try:
                    results[key], texts[precision] = self._probe(ctx, p, name, precision)
                except (torch.OutOfMemoryError, InsufficientMemoryError) as err:
                    results[key] = {"error": f"{type(err).__name__}: {err}"}
                finally:
                    gc.collect()
                    if ctx.device.type == "cuda":
                        torch.cuda.empty_cache()
            ref = texts.get("fp32")
            for precision, outs in texts.items():
                if ref is not None and precision != "fp32":
                    same = sum(a == b for a, b in zip(ref, outs, strict=True))
                    results[f"{name}/{precision}"]["agreement_with_fp32"] = same / len(ref)
        return {"probe": results}

    def _probe(
        self, ctx: RunContext, p: ProbeParams, name: str, precision: str
    ) -> tuple[dict[str, Any], list[str]]:
        dev = ctx.device
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        fm = FoundationModel(name, device=dev, precision=precision)
        row: dict[str, Any] = {
            **fm.describe(),
            "load_s": round(fm.load_seconds, 2),
            "mem_loaded_mib": _mib(dev),
        }
        try:
            # compatibility: finite logits on a plain prompt
            with torch.no_grad():
                ids = fm.tokenizer("The sequence a b c reversed is", return_tensors="pt")
                logits = fm.model(**{k: v.to(dev) for k, v in ids.items()}).logits
            row["finite_logits"] = bool(torch.isfinite(logits).all())

            # capability (val split, base model)
            texts: list[str] = []
            tasks: dict[str, Any] = {}
            n_new, t_gen = 0, 0.0
            for spec in p.tasks:
                exs = make_eval_set(spec, "val", p.eval_size, ctx.seed)
                prompts = [
                    build_prompt(fm, spec, ex, "val", p.shots, ctx.seed, i, p.max_new_tokens)
                    for i, ex in enumerate(exs)
                ]
                t0 = time.perf_counter()
                answers = answer(fm, prompts, spec.family, p.max_new_tokens, p.batch_size)
                t_gen += time.perf_counter() - t0
                n_new += sum(a.generation.new_tokens for a in answers)
                k = sum(a.correct for a in answers)
                tasks[spec.task_id] = {
                    "exact_match": k / len(answers),
                    "interval": wilson_interval(k, len(answers)),
                    "parse_rate": sum(a.prediction is not None for a in answers) / len(answers),
                    "shots_kept": min(len(a.prompt.demos) for a in answers),
                }
                texts += [a.generation.text for a in answers]
            row["tasks"] = tasks
            row["mean_exact_match"] = float(np.mean([t["exact_match"] for t in tasks.values()]))
            row["gen_tokens_per_s"] = round(n_new / t_gen, 1)
            row["mem_peak_eval_mib"] = _mib(dev, peak=True)

            # long-context generation memory
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            filler = " ".join(["a b c d ->"] * p.long_prompt_tokens)
            ids_long = fm.tokenizer(filler, add_special_tokens=False)["input_ids"]
            long_text = str(
                fm.tokenizer.decode(ids_long[: min(p.long_prompt_tokens, fm.max_context)])
            )
            fm.generate([long_text] * p.long_prompt_batch, max_new_tokens=8, batch_size=64)
            row["mem_peak_long_prompt_mib"] = _mib(dev, peak=True)

            # adaptation memory and speed
            fm.attach_lora(p.lora)
            rng = numpy_generator(ctx.seed, "probe-train")
            specs = p.tasks

            def sample(n: int, r: np.random.Generator) -> list[TrainingExample]:
                out = []
                for _ in range(n):
                    spec = specs[int(r.integers(len(specs)))]
                    ex = sample_example(spec, "train", r)
                    idx = int(r.integers(1 << 30))
                    tp = build_prompt(fm, spec, ex, "train", p.shots, ctx.seed, idx, 0)
                    out.append(training_example(tp, spec))
                return out

            res = train_adapter(fm, sample, p.adaptation, rng)
            row.update(
                {
                    "lora_trainable_params": res.trainable_params,
                    "mem_preflight_mib": None
                    if res.preflight_peak_mib is None
                    else round(res.preflight_peak_mib, 1),
                    "mem_peak_train_mib": None if res.peak_mib is None else round(res.peak_mib, 1),
                    "train_s_per_step": round(res.seconds / res.steps, 3),
                    "train_loss_first_last": [round(res.losses[0], 3), round(res.losses[-1], 3)],
                    "base_unchanged": res.base_unchanged,
                }
            )
        finally:
            fm.close()
        return row, texts
