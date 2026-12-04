"""Foundation model wrapper: loading, tokenisation, context management, greedy inference,
adapters and model versioning (synapse.md section 6.3).

* **Loading** only from a verified local copy (``registry``); never from the network.
* **Frozen base.** Every base parameter has ``requires_grad=False``. Only LoRA parameters can
  be trained (``attach_lora``).
* **Versioning.** The model version seen by provenance is the base digest (hash of the
  downloaded files) combined with the active adapter's digest, so the base model and every
  adapted variant are distinct, reproducible identities (``model_ref``).
* **Context management.** ``fit_prompt`` drops few-shot demonstrations until the prompt and the
  generation budget fit the context window, and reports how many were kept.
* **No remote code.** ``transformers`` can fetch compute kernels from the Hub at run time
  ("hub kernels", enabled by default when the ``kernels`` package is present). That would
  make results depend on code downloaded during the run, so it is disabled here
  (``USE_HUB_KERNELS=NO``) before ``transformers`` is imported, and models load with
  ``local_files_only=True`` and ``trust_remote_code=False``.
* **Inference** is greedy (deterministic), batched with left padding, and stops at the first
  newline. The confidence of a generation is the geometric-mean probability of its tokens.
"""

from __future__ import annotations

import gc
import hashlib
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from synapse.experience.records import ModelRef
from synapse.foundation.lora import LoRAConfig, inject_lora, lora_modules
from synapse.foundation.registry import ModelManifest, get_spec, load_manifest, local_dir

os.environ["USE_HUB_KERNELS"] = "NO"  # see module docstring; set before transformers loads
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

PRECISIONS: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    new_tokens: int
    confidence: float | None


@dataclass(frozen=True)
class AdapterInfo:
    id: str
    digest: str


class FoundationModel:
    def __init__(
        self,
        name: str,
        *,
        device: torch.device,
        precision: str = "fp32",
        root: Path | None = None,
        verify: bool = True,
        max_context: int | None = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.spec = get_spec(name)
        self.manifest: ModelManifest = load_manifest(self.spec, root, verify=verify)
        self.device = device
        self.precision = precision
        self.dtype = PRECISIONS[precision]
        path = str(local_dir(self.spec, root))
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=self.dtype,
            local_files_only=True,
            trust_remote_code=False,
            use_kernels=False,
        )
        self.model: Any = model.to(device)  # type: ignore[arg-type]
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.load_seconds = time.perf_counter() - t0
        window = int(getattr(self.model.config, "max_position_embeddings", 2048))
        self.max_context = min(window, max_context) if max_context else window
        self.adapter: AdapterInfo | None = None
        self.lora_config: LoRAConfig | None = None

    # ---------------------------------------------------------------- identity
    @property
    def base_digest(self) -> str:
        return self.manifest.digest

    @property
    def adapters_active(self) -> bool:
        mods = lora_modules(self.model)
        return bool(mods) and all(m.enabled for m in mods.values())

    def model_ref(self, source_run: str | None = None) -> ModelRef:
        """Provenance identity of the model as it currently computes (adapter on or off)."""
        if self.adapters_active:
            if self.adapter is None:
                raise RuntimeError("adapters are active but unsaved: save before recording")
            digest = hashlib.sha256(f"{self.base_digest}+{self.adapter.digest}".encode())
            ckpt, weights = f"adapter:{self.adapter.id}", digest.hexdigest()
        else:
            ckpt, weights = "base", self.base_digest
        return ModelRef(
            kind="foundation",
            name=self.spec.short,
            checkpoint_id=ckpt,
            weights_digest=weights,
            source_run=source_run,
        )

    # ---------------------------------------------------------------- adapters
    def attach_lora(self, cfg: LoRAConfig) -> list[str]:
        wrapped = inject_lora(self.model, cfg)
        self.lora_config = cfg
        self.adapter = None  # fresh, untrained, unsaved
        return wrapped

    # ---------------------------------------------------------------- tokens / context
    def n_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def fit_prompt(
        self, build: Callable[[int], str], k: int, max_new_tokens: int
    ) -> tuple[str, int]:
        """Largest ``j <= k`` such that ``build(j)`` plus the generation budget fits."""
        budget = self.max_context - max_new_tokens
        for j in range(k, -1, -1):
            text = build(j)
            if self.n_tokens(text) <= budget:
                return text, j
        raise ValueError("prompt does not fit the context window even without demonstrations")

    # ---------------------------------------------------------------- inference
    @torch.no_grad()
    def generate(
        self, prompts: Sequence[str], max_new_tokens: int, batch_size: int = 16
    ) -> list[Generation]:
        """Greedy decoding with a KV cache, left padding and explicit position ids.

        Written out instead of ``model.generate`` for memory: only the last position's logits
        are computed (``logits_to_keep=1``) and only the chosen tokens' log-probabilities are
        kept, never the full ``[batch, steps, vocab]`` score tensor (151k-token vocabularies
        made that tensor alone exceed the GTX 1650's memory in the first probe).
        """
        was_training = self.model.training
        self.model.eval()
        out: list[Generation] = []
        stop = torch.tensor(sorted(self._stop_ids()), device=self.device)
        pad = int(self.tokenizer.pad_token_id)
        for i in range(0, len(prompts), batch_size):
            chunk = list(prompts[i : i + batch_size])
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            ids = enc["input_ids"].to(self.device)
            mask = enc["attention_mask"].to(self.device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            res = self.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos,
                use_cache=True,
                logits_to_keep=1,
            )
            past, logits = res.cache, res.logits[:, -1].float()
            next_pos = pos[:, -1:] + 1
            finished = torch.zeros(len(chunk), dtype=torch.bool, device=self.device)
            tokens, logps = [], []
            for _ in range(max_new_tokens):
                lp = logits.log_softmax(-1)
                tok = lp.argmax(-1)
                tokens.append(torch.where(finished, pad, tok))
                logps.append(lp.gather(-1, tok[:, None]).squeeze(-1))
                finished |= torch.isin(tok, stop)
                if bool(finished.all()):
                    break
                mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
                res = self.model(
                    input_ids=tok[:, None],
                    attention_mask=mask,
                    position_ids=next_pos,
                    cache=past,
                    use_cache=True,
                )
                past, logits = res.cache, res.logits[:, -1].float()
                next_pos = next_pos + 1
            new = torch.stack(tokens, 1).tolist()
            chosen = torch.stack(logps, 1)
            lengths = enc["attention_mask"].sum(1).tolist()
            stop_set = set(stop.tolist())
            for b in range(len(chunk)):
                row = new[b]
                n = len(row)
                for j, t in enumerate(row):  # cut at (and including) the stop token
                    if t in stop_set:
                        n = j + 1
                        break
                text = str(self.tokenizer.decode(row[:n], skip_special_tokens=True))
                conf = float(chosen[b, :n].mean().exp()) if n else None
                out.append(Generation(text, int(lengths[b]), n, conf))
            del past, res
        self.model.train(was_training)
        return out

    def _stop_ids(self) -> set[int]:
        eos = self.tokenizer.eos_token_id
        return {*self._newline_ids(), *([int(eos)] if eos is not None else [])}

    def _newline_ids(self) -> set[int]:
        if not hasattr(self, "_nl"):
            vocab = self.tokenizer.get_vocab()
            self._nl = {
                i for i in vocab.values() if "\n" in self.tokenizer.decode([i]) and i is not None
            }
        return self._nl

    # ---------------------------------------------------------------- resources
    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.spec.name,
            "repo": self.spec.short,
            "license": self.spec.license,
            "base_digest": self.base_digest,
            "precision": self.precision,
            "max_context": self.max_context,
            "params": self.parameter_counts(),
        }
