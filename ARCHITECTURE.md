# Architecture

SYNAPSE is a modular monolith in Python (`src/synapse`). This document describes what exists;
planned components are listed in `ROADMAP.md`, not here.

```
cli ──► experiments ──► neural ──► tasks
            │              │         ▲
            ├──► evaluation ┘        │ (evaluation imports tasks + model protocol only, never training)
            ├──► foundation ─────────┤ (pretrained LM engine; text codec over the same tasks)
            ├──► controller ──► knowledge, experience (rules); controller.neural_learner ──► neural
            ├──► experience ─────────┤ (validation uses the tasks' reference solvers)
            ├──► knowledge ──► experience
            └──► core (config, seeding, device, provenance, checkpoint, tracking, logging)
```

`core` imports nothing from the other packages. `evaluation` does not import `neural.training`,
`neural.continual` or any experiment: it can measure a model without trusting its training code.
`experience` and `knowledge` import neither `neural` nor any experiment: they hold references to
models (checkpoint id, weights digest), never models. `foundation` and `neural` never import
each other (spec §16): the two engines meet only in experiments, through `Experience` records.
`controller` (rules, decisions, policy) imports neither engine; it reaches the internal learning
system through the `Learner` protocol, implemented for the neural engine in
`controller/neural_learner.py`.

## Core infrastructure (Phase 0)

| Module | Responsibility | Key interface |
|---|---|---|
| `core/config.py` | Typed YAML configs; unknown keys are errors; dotted CLI overrides; canonical config hash | `ExperimentConfig`, `load_config`, `config_hash` |
| `core/seeding.py` | Global seeding, deterministic kernels, named independent RNG streams, RNG state capture | `seed_everything`, `derive_seed`, `torch_generator`, `numpy_generator` |
| `core/device.py` | Device/dtype resolution with CPU fallback; VRAM budget check; GPU memory/clock/temperature snapshot | `resolve_device`, `check_memory_budget`, `gpu_snapshot` |
| `core/provenance.py` | Git state (commit, dirty, diff) and environment fingerprint | `git_state`, `environment_fingerprint` |
| `core/checkpoint.py` | Atomic, SHA-256-verified checkpoints with lineage and pinning | `CheckpointManager`, `weights_digest` |
| `core/tracking.py` | Tracker protocol; JSONL ground truth; MLflow mirror | `Tracker`, `JsonlTracker`, `MlflowTracker` |
| `core/logging.py` | Console and per-run `events.log` | `configure_console`, `run_logger` |
| `experiments/base.py` | Experiment interface, run context, registry | `Experiment`, `RunContext`, `register_experiment` |
| `experiments/runner.py` | Run lifecycle, seed sweeps, resume, reproduce | `run_experiment`, `resume_run`, `reproduce_run` |
| `diagnostics.py` | `synapse env-check` | `run_env_check` |

## Neural Research Engine (Phase 1)

| Module | Responsibility | Key interface |
|---|---|---|
| `tasks/vocab.py` | One fixed vocabulary (4 specials, 11 op tokens, 32 symbols = 47 tokens), versioned | `VOCAB_SIZE`, `op_id`, `sym_id`, `VOCAB_VERSION` |
| `tasks/families.py` | Task specs with generators and independent reference solvers | `TransformTask`, `ComposeTask`, `SequenceTask`, `InductionTask`, `TaskSpec` |
| `tasks/data.py` | Hash-based splits, evaluation sets, training streams, batching | `assign_split`, `make_eval_set`, `TaskStream`, `collate`, `Batch` |
| `neural/models.py` | MLP and decoder-only Transformer behind `target_logits(batch)` | `SequenceModel`, `build_model`, `MLPConfig`, `TransformerConfig` |
| `neural/training.py` | Optimizer/scheduler registry, masked loss, one training step, weight-change stats | `train_step`, `build_optimizer`, `build_scheduler` |
| `neural/continual.py` | Continual-learning baselines | `ReservoirBuffer`, `EWC` |
| `evaluation/evaluator.py` | Exact match, token accuracy, NLL, ECE on frozen sets | `EvalSet`, `evaluate` |
| `evaluation/metrics.py` | ACC, BWT, FWT, forgetting from the accuracy matrix; seed aggregation with t-intervals | `continual_metrics`, `aggregate` |
| `evaluation/report.py` | Markdown tables and figures from run directories | `write_report` (`synapse report`) |
| `experiments/multitask.py` | Joint training; generalisation to held-out inputs, lengths, rule parameters, compositions | `multitask` |
| `experiments/sequential.py` | Sequential learning with naive / joint / independent / replay / ewc | `sequential` |

## Experience and Knowledge System (Phase 2)

| Module | Responsibility | Key interface |
|---|---|---|
| `experience/records.py` | Immutable experience record (spec §6.4 fields); epistemic categories; id = hash of the interaction | `Experience`, `ModelRef`, `Provenance`, `Verification` |
| `experience/validation.py` | The only path to `verified`: reference-solver output, split recomputation, provenance checks | `ExperienceValidator` |
| `knowledge/store.py` | One SQLite file, logically separate tables; append-only by triggers; versioned rows; provenance edges; content digest | `KnowledgeStore` |
| `knowledge/episodic.py` | Episodic memory: experiences + `produced_by` / `recorded_in` edges; idempotent | `EpisodicMemory` |
| `knowledge/semantic.py` | Semantic memory: versioned statements; verified-evidence rule; performance derivation | `SemanticMemory`, `Statement`, `derive_performance` |
| `knowledge/skills.py` | Skill data model (spec §6.5) and lifecycle state machine with event log | `Skill`, `SkillLibrary`, `SkillPolicy`, `ValidationRecord` |
| `knowledge/programs.py` | Executable string programs; primitives implemented independently of the task generators | `StringProgram`, `PRIMITIVES` |
| `knowledge/induction.py` | Deterministic skill inducer for string families; train-split only | `induce_string_skill`, `LeakageError` |
| `knowledge/provenance.py` | Derivation graph queries | `trace`, `dependents` |
| `knowledge/base.py` | One handle on all stores of a database | `KnowledgeBase` |
| `evaluation/skill_eval.py` | Runs a skill on a frozen example set, compares with generator targets | `evaluate_skill` |
| `neural/inference.py` | Greedy decoding (the model's actual output, recorded in experiences) | `greedy_decode` |
| `experiments/collect.py` | Collect → validate → store → derive statements → induce/validate/approve skills | `collect` |

## Foundation Model Engine (Phase 3)

| Module | Responsibility | Key interface |
|---|---|---|
| `foundation/registry.py` | Catalog of pinned model revisions; explicit download; SHA-256 manifest verified on load | `CATALOG`, `download` (`synapse fm download`), `load_manifest` |
| `foundation/engine.py` | Load (local only, no hub kernels, no remote code), frozen base, context fitting, greedy batched generation with confidence, model identity | `FoundationModel`, `Generation` |
| `foundation/codec.py` | Task tokens ↔ one line of text; few-shot prompt layout; parser | `render_line`, `few_shot_prompt`, `parse_output`, `CODEC_VERSION` |
| `foundation/prompting.py` | Train-split demonstrations, prompts fitted to the context, answers | `build_prompt`, `answer`, `training_example` |
| `foundation/lora.py` | LoRA on `nn.Linear`: inject/remove, switch off in place, state dict | `LoRAConfig`, `inject_lora`, `adapters_disabled` |
| `foundation/adapters.py` | Atomic adapter checkpoints bound to the base digest, with lineage | `AdapterStore` |
| `foundation/adaptation.py` | Controlled LoRA training: memory preflight, fixed budget, base digest before/after | `train_adapter`, `AdaptationConfig` |
| `experiments/fm_probe.py` | Model selection: memory, compatibility, capability per candidate and precision | `fm_probe` |
| `experiments/fm_adapt.py` | Base eval → adaptation → adapted eval on the same prompts → experiences, statements | `fm_adapt` |

## Learning Controller (Phase 4)

| Module | Responsibility | Key interface |
|---|---|---|
| `controller/policy.py` | All decision thresholds and the strategy ladder; version + digest recorded with each decision | `ControllerPolicy` |
| `controller/decisions.py` | Decision records (type, rule, explanation, assessment of the eight §6.7 criteria, measurements, evidence); append-only, hash-chained log in the knowledge store | `Decision`, `Assessment`, `DecisionLog` |
| `controller/controller.py` | The rules: STORE/REJECT (admission), EXTRACT/UPDATE (skills), ADAPT, CONSOLIDATE/ROLLBACK (review); val-only measurements, train-only learning data | `LearningController` |
| `controller/learner.py` | What the controller needs from a learning system | `Learner`, `AdaptPlan` |
| `controller/neural_learner.py` | `Learner` for the neural engine: pinned checkpoints, verified restore, naive/replay adaptation | `NeuralLearner` |
| `experiments/controlled.py` | Stream of stages driven by the controller, or by uncontrolled baselines (`naive`, `replay`) | `controlled` |

Decision edges: `decision --about--> subject`, `--cites--> evidence`, `--admits-->`/`--rejects-->
experience`, `--acts_on--> decision` (a review names its ADAPT), `--follows--> previous decision`,
`--restores--> checkpoint`, `--consolidates--> checkpoint`, `--produced--> skill`.

Skill lifecycle (`knowledge/skills.py`):

```
candidate ──validate──► validated ──approve──► approved ──deprecate──► deprecated
    └──reject──► rejected ◄──reject──┘           │
                                                  ├─reverify(pass)─► approved
                                                  └─reverify(fail)─► deprecated
validated/approved/rejected/deprecated ──revise──► candidate (next version)
```

Provenance edges point from derived to source: `statement --derived_from--> experience
--produced_by--> checkpoint:<id>@<weights digest>`, `experience --recorded_in--> run:<id>`,
`skill --induced_from--> experience`, `skill@v+1 --follows--> skill@v`,
`checkpoint:adapter:<id>@<digest> --derived_from--> checkpoint:base@<digest>` and
`--trained_in--> run:<id>`.

### Task families

| Family | Prompt → target | Generalisation splits |
|---|---|---|
| `transform` | `<op> x1..xn → f(x)`; reverse, rotate1/2, caesar3, sort, swap_pairs | test (unseen inputs), test_length |
| `compose` | `<outer> <inner> x → outer(inner(x))` | test, test_length, held-out compositions (as eval tasks) |
| `sequence` | `<seq_rule> x0..x4 → x5..x7` (mod 31); arith, geom, fib | test, test_theta (held-out step/ratio) |
| `induction` | `<ind_rule> a1 b1 .. a4 b4 <qry> q → answer`; shift, lookup | test, test_theta (held-out shift) |

## Design decisions

1. **Run directory is the source of truth.** Config, environment, metrics, logs, checkpoints and
   summary are plain files. MLflow mirrors them and can be turned off.
2. **Experiments own the science, the runner owns everything else.** Seeding, provenance,
   tracking, status and failure recording are implemented once, in the runner.
3. **Reproducibility is tested, not claimed.** Tests check bit-identical reproduction, bit-exact
   resume (Phase 0 smoke run, and sequential runs at stage boundaries), and that a dirty git tree
   is refused.
4. **Named RNG streams.** `derive_seed(seed, "data", "train")` gives each consumer its own stream
   (SHA-256 based, pinned by a test), so adding a random component does not change existing data.
5. **Leakage prevention by construction.** A standard example's split is a hash of
   `(task_id, prompt)`, the same for every seed and consumer. Training streams and the replay
   buffer can only contain train-split prompts; length and theta splits come from input regions
   the training distribution never produces. Tests assert disjointness for every family.
6. **Reference solvers.** Every family has a solver that derives the target from the prompt
   alone, written separately from the generator; it must score 100% on every split. This caught
   nothing so far but rules out ambiguous examples (e.g. a geometric sequence starting at 0).
7. **One model interface.** Models expose `target_logits(batch) -> [B, T, V]`. For the
   Transformer, teacher-forced exact match equals greedy-decoding exact match (if every
   teacher-forced argmax is right, greedy decoding reproduces the same prefix at every step), so
   evaluation needs no generation loop.
8. **Built-in consistency check for continual-learning methods.** Stage 0 of naive, replay, ewc,
   independent and joint is the same computation (same init, same stream, replay starts at stage
   1, EWC penalty starts after stage 0); a test asserts identical stage-0 results.
9. **Hyperparameters are not tuned on reported data.** EWC lambda is selected on a separate seed
   (7) using validation curves only (`scripts/select_ewc_lambda.py`).
10. **fp32 by default.** On the GTX 1650 (no tensor cores) fp16 GEMM measured ~4x slower than
    fp32 (EXPERIMENTS.md, ENV-001).

11. **Append-only knowledge.** Knowledge is never edited in place. A revision, status change or
    deprecation is a new version pointing at the old one, and SQLite triggers reject UPDATE
    and DELETE. The history of how a piece of knowledge was acquired stays queryable.
12. **Verification is external to the producer.** An experience becomes `verified` only through
    `ExperienceValidator`, whose expected output comes from the task's reference solver. A
    `verified` statement must cite verified experiences. A skill becomes `validated` only through a
    `ValidationRecord` from `evaluation/skill_eval.py`.
13. **Leakage guards in depth.** The validator rejects a record whose recorded split disagrees
    with the prompt hash; the inducer raises `LeakageError` on non-train data and re-checks the
    hash; skill validation uses val; test results are written to the summary only, after all
    decisions.
14. **Experience id = interaction.** The id hashes task, context, input, prediction, model and
    verification, not the timestamp, cost or recording run. A reproduced run yields the same
    ids (verified on P2-COLLECT seed 42); every recording run is linked by an edge.
15. **One store per run** by default, so a run never reads knowledge it did not create
    (spec §16: no silent contamination of evaluations).
16. **Transparent skill policy.** Approval thresholds (`SkillPolicy`) are config values and are
    written into each lifecycle event's reason.

17. **Pretrained models are pinned, verified and local.** A catalog name means one commit; the
    files are hashed at download and re-verified on load; experiments never download, never
    run remote code and never fetch Hub kernels.
18. **One base model in memory, adapters switched in place.** Base and adapted model are two
    states of one module; an adapter-off re-run must reproduce the base answers exactly.
19. **The same prompts for base and adapted model.** Prompts (including demonstrations, always
    from the train split) are built once per seed and reused, so the comparison varies only the
    weights.

20. **Learning reads only admitted experience.** A STORE decision `admits` verified records;
    skills and parameter updates read nothing else. Rejected records stay in episodic memory as
    observations.
21. **The controller has no hidden state.** Protected tasks and harmful strategies are
    recomputed from the decision log; every decision names its policy (version + digest) and
    its parent, so the log is a verifiable hash chain and explains every later decision.
22. **Every update is reviewed on val data and reversible.** The pre-update state is a pinned,
    hashed checkpoint; ROLLBACK reloads it and the controller checks the weights digest.

## Known limitations

- Runs within a sweep execute sequentially in one process; no parallel or multi-GPU execution.
- Sequential runs resume only at stage boundaries; multitask runs resume at checkpoint steps.
  After a resume, `metrics.jsonl` repeats the steps between the last checkpoint and the crash.
- `check_memory_budget` counts parameters, gradients and optimizer state only. Activation memory
  is small at Phase 1 sizes (peak ~130 MiB measured) and is recorded per run (`peak_gpu_mib`).
- Task identity is given by op tokens in the prompt (task-incremental setting). Class- or
  domain-incremental settings without task identity are not implemented.
- The `sequence` family has a small standard input space (~900 prompts per rule); its
  meaningful generalisation test is `test_theta`.
- The EWC Fisher is the empirical Fisher (true targets), a common approximation.
- MLflow 3.18 with SQLite emits SQLAlchemy deprecation warnings; harmless.
- The skill inducer searches a hand-specified primitive set (9 primitives, depth ≤ 2). Finding
  `reverse` for `reverse` is a search result over a space that contains it, not learning.
  Programs are length-agnostic, so their length generalisation is by construction.
- No inducer for sequence/induction families; no causal knowledge store; no knowledge import
  across runs (ROADMAP.md, Phase 2 limitations).
- The controller drives only the neural engine so far (no `Learner` for the foundation model).
  CONSOLIDATE is bookkeeping (pinned checkpoint, protected set, rehearsal source), not a
  separate slow-weight representation.
- An experience store keeps the first recording's provenance in the record; later recordings
  of the same interaction appear only as `recorded_in` edges.
