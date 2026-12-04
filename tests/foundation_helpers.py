"""A tiny, randomly initialised causal LM with a character tokenizer, built locally.

Lets the foundation-engine tests run offline and on CPU: no pretrained model is downloaded.
``install_tiny`` writes it under ``root`` in the registry layout (with a manifest) and adds a
catalog entry named ``tiny``.
"""

from __future__ import annotations

import json
import string
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from synapse.foundation import registry

TINY = registry.ModelSpec("tiny", "local/tiny-llama", "0" * 40, "test-only", 0)


def _tokenizer() -> object:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    chars = sorted(set(string.ascii_letters + string.digits + string.punctuation + " \n"))
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocab.update({c: i + 3 for i, c in enumerate(chars)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("[\\s\\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )


def build_tiny(directory: Path, seed: int = 0) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    tok = _tokenizer()
    cfg = LlamaConfig(
        vocab_size=len(tok),  # type: ignore[arg-type]
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
        tie_word_embeddings=True,
    )
    torch.manual_seed(seed)
    model = LlamaForCausalLM(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tok.save_pretrained(directory)  # type: ignore[attr-defined]


def install_tiny(root: Path, monkeypatch: pytest.MonkeyPatch) -> registry.ModelSpec:
    target = registry.local_dir(TINY, root)
    if not (target / registry.MANIFEST).is_file():
        build_tiny(target)
        files = registry._hash_files(target)
        manifest = registry.ModelManifest(
            TINY.name, TINY.repo_id, TINY.revision, files, registry._digest(files)
        )
        (target / registry.MANIFEST).write_text(json.dumps(asdict(manifest)))
    monkeypatch.setitem(registry.CATALOG, TINY.name, TINY)
    monkeypatch.setenv("SYNAPSE_MODELS_DIR", str(root))
    return TINY
