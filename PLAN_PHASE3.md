# SYNAPSE — Phase 3 Plan: Foundation Model Engine

Status: complete (2026-12-04); results P3-PROBE and P3-ADAPT in `EXPERIMENTS.md`. The user approved downloading and using a suitable
small open-weight model, on condition that the choice is reported.

Spec scope (`synapse.md` §14, Phase 3): select a compatible small pretrained model; inference
abstraction; adapter management; controlled adaptation; model experience logging.
Deliverable: *a foundation model connected to the SYNAPSE architecture.*

Out of scope (later phases): deciding *when* to adapt (Learning Controller, Phase 4), EXP-001
comparisons (Phase 5).

## 1. Design

```
experiments/fm_probe.py ─┐
experiments/fm_adapt.py ─┼─► foundation (registry, engine, codec, prompting, lora, adapters,
                         │                adaptation) ──► tasks (generators, reference solvers)
                         ├─► experience (records, validation)
                         └─► knowledge  (episodic, semantic, provenance)
```

* `synapse.foundation` never imports `synapse.neural`, and vice versa (spec §16: keep the two
  engines independent). Both produce `Experience` records verified by the same validator.
* **No implicit downloads.** `synapse fm download NAME` is the only code path that contacts the
  Hugging Face Hub. Catalog entries pin a commit; a manifest stores the SHA-256 of every file
  and is re-verified on load. The base model's identity in provenance is the digest of those
  hashes.
* **No remote code at run time.** `transformers` fetches compute kernels from the Hub by default
  when the `kernels` package is installed (it is, as a dependency). The first probe run did this
  silently when the model entered training mode, and the kernel failed to compile. The engine
  now sets `USE_HUB_KERNELS=NO` and loads with `use_kernels=False`,
  `trust_remote_code=False`, `local_files_only=True` (tested).
* **Frozen base, LoRA adapters.** LoRA is implemented directly on `nn.Linear` (about a hundred
  lines; explicit parameters, initialisation and serialisation). `B = 0` at init, so a fresh
  adapter is the identity (tested). Adapters can be switched off in place, so the base and the
  adapted model are compared without loading the base model twice (spec §11).
* **Model versioning.** `ModelRef(kind="foundation")`: checkpoint `base` with the base digest,
  or `adapter:<id>` with `sha256(base digest + adapter tensor digest)`.

## 2. Text interface (`codec`, `prompting`)

Tasks are token sequences; the model reads and writes text. One line per example, e.g.
`reverse: c a f b -> b f a c`, `seq_arith: 3 7 11 15 19 -> 23 27 0`,
`ind_shift: a>d b>e c>f ? g -> j`. The continuation's first line is parsed back to task tokens;
unparsable output is recorded as an empty prediction (a verified failure) with the raw text.

Few-shot prompts: `k` demonstrations of the same task, **always from the train split** and never
equal to the query (tested), so val/test examples never appear in prompts. Context management
drops demonstrations until prompt + generation budget fit the window and records how many were
kept.

## 3. Controlled adaptation

Bounded and checked: only adapter parameters trainable (asserted); a memory preflight (one
forward/backward on the longest batch) runs before training and refuses budgets over 90% of
VRAM; fixed steps, seeded data, logged loss; base weights hashed before and after (must be
bit-identical); loss on completion tokens only; training data from the train split only
(`training_example` refuses other splits). Adapters are saved atomically with SHA-256 and the
base digest; loading refuses a different base or a corrupted file.

## 4. Model selection (`fm_probe`)

Candidates (all Apache-2.0, pinned revisions): SmolLM2-135M/360M-Instruct, Qwen2.5-0.5B-Instruct,
Qwen3-0.6B. For each model and precision, one at a time: load memory, finite logits, fp16-vs-fp32
greedy agreement, 3-shot exact match on val examples of eight tasks, parse rate, throughput,
long-prompt generation memory, LoRA training memory and speed. The choice and its numbers are
recorded in `EXPERIMENTS.md` (P3-PROBE).

## 5. Deliverable experiment `fm_adapt`

Per seed: base evaluation on val/test/test_length/test_theta prompts → experiences; LoRA
adaptation on train-split prompts of `adapt_tasks`; adapter saved and re-loaded through its
checks; adapted evaluation on the **same prompts** → experiences; adapter-off consistency check
(must reproduce the base answers exactly); performance statements for both identities; edges
`adapter --derived_from--> base`, `adapter --trained_in--> run`. Tasks outside `adapt_tasks`
measure transfer and interference.

An improvement after adaptation is reported as what it is, higher exact match on held-out
examples of the same task distributions. It is not evidence of a new general capability
(spec §6.3); `test_length`, `test_theta` and untrained tasks are the checks against that reading.

## 6. Exit criteria

* Models load only from verified local copies; no network access or remote code at run time.
* Base frozen; adaptation changes adapter parameters only (digest check); memory preflight.
* Adapter save/load integrity and base binding tested; base vs adapted compared in one process.
* Foundation experiences verified by the reference solvers and stored with provenance that
  reaches the base model and the training run.
* `fm_adapt` runs end to end on the selected model for 3 seeds.
