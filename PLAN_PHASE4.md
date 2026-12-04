# SYNAPSE — Phase 4 Plan: Learning Controller

Status: complete (2026-12-04); result P4-CTRL in `EXPERIMENTS.md`.

Spec scope (`synapse.md` §14, Phase 4): decision policies; learning eligibility evaluation;
skill update decisions; parameter update decisions; rollback; record every learning decision.
Deliverable: *a unified hybrid learning controller.* Spec §4.3 and §6.7 define the decision
types (STORE, REJECT, EXTRACT, UPDATE, ADAPT, CONSOLIDATE, ROLLBACK), the criteria (novelty,
reliability, repeatability, generalization potential, transfer potential, interference risk,
computational cost, expected learning value) and require transparent, configurable rules first
(no reinforcement learning, no self-modifying algorithms).

Out of scope: EXP-001's four-group comparison (Phase 5); learned controllers (later research).

## 1. Design

```
experiments/controlled.py ──► controller.LearningController ──► knowledge (episodic, skills,
          │                          │   (rules, decisions)          semantic, store, edges)
          │                          └──► experience (records)
          └──► controller.NeuralLearner ──► neural (model, training, inference), core.checkpoint
```

* `controller.controller`, `controller.decisions` and `controller.policy` import neither
  `neural` nor `foundation`. The internal learning system is reached through the `Learner`
  protocol (`snapshot`, `restore`, `measure`, `attempt`, `adapt`); `NeuralLearner` implements it
  for the Neural Research Engine.
* **No hidden state.** The protected set (consolidated tasks) and the strategies that harmed
  protected tasks are recomputed from the decision log, so the log alone explains later
  decisions.
* **Decision log.** Table `decisions` in the knowledge store (append-only like every table;
  additive, no schema bump: stores without decisions keep their old digest). Each decision
  carries type, subject, rule, explanation, policy label (version + digest), assessment,
  measurements, evidence count and digest, the decisions it acts on, and its parent: the log is
  a hash chain (`verify_chain`). Evidence is stored as edges (`cites`, `admits`, `rejects`,
  `acts_on`, `follows`, `restores`, `consolidates`, `produced`). Wall-clock values go in
  `timing`, excluded from ids and digests, so reproduced runs give identical decision ids.

## 2. Rules (`ControllerPolicy`, version `rules/1`)

| decision | rule | condition |
|---|---|---|
| REJECT | `reject/failed-validation` | records the validator rejected (kept as observations) |
| REJECT | `reject/unreliable-batch` | batch reliability < `min_batch_reliability`: the verified records of the batch are quarantined too |
| STORE | `store/verified` | otherwise: verified records are **admitted** (the only experience learning may read) |
| EXTRACT | `extract/no-approved-skill` | string family, no approved skill, ≥ `min_skill_evidence` admitted train records, and more evidence than the last failed extraction |
| UPDATE | `update/reverified` / `update/deprecated` | an approved skill exists: re-verify it on fresh val examples and on all admitted evidence; failure deprecates it and re-extraction follows (`extract/after-deprecation`) |
| STORE | `skill/no-inducer`, `skill/insufficient-evidence`, `skill/no-new-evidence` | no skill action |
| STORE | `adapt/insufficient-evidence`, `adapt/already-competent`, `adapt/skill-covers`, `adapt/low-value` | no parameter update, in this order |
| ADAPT | `adapt/below-target` | val exact match < `target_accuracy`, enough evidence, expected value ≥ `min_expected_value` |
| ROLLBACK | `rollback/protected-harm` | after an attempt, a protected task's val exact match dropped by more than `protected_tolerance` |
| ROLLBACK | `rollback/no-gain` | target task's val gain < `min_gain` |
| CONSOLIDATE | `consolidate/accepted` | otherwise: the update is kept, the task becomes protected and its admitted experience a rehearsal source |

Strategies are tried in policy order (`naive`, then `replay`) within the cost budget
`max_steps_per_event`. `replay` needs protected tasks; a strategy that caused a
`rollback/protected-harm` is skipped later (`skip_harmful_strategies`). Rollback restores the
pre-update checkpoint from disk (SHA-256 verified) and the controller checks that the weights
digest equals the pre-update digest.

Criteria (all recorded with every ADAPT and adapt-related STORE decision): novelty = share of
admitted train attempts the producing model got wrong; reliability = admitted / stored train
records; repeatability = number of admitted train records; generalization = distinct inputs /
records (acceptance is decided on unseen val inputs); transfer = other tasks sharing a component
op; interference risk = number of protected tasks (one shared network) and the strategies that
harmed them; cost = optimisation steps; expected value = (target − val) × reliability.

## 3. Data rules

* Learning (skills and parameters) reads only admitted, verified **train-split** experience;
  `training_data` re-checks every example's split.
* Decisions measure on **val** sets only; any other split raises `LeakageError`. Test sets are
  evaluated after each stage for the report and never passed to the controller.

## 4. Experiment `controlled` (P4-CTRL)

The four P1-SEQ string tasks (reverse → caesar3 → rotate2 → swap_pairs) and a revisit of
reverse; per stage 5000 train + 200 val attempts by the current model and 50 mislabelled records
(val prompts recorded as train: an unreliable source). Modes: `controlled`, and two uncontrolled
baselines on the same data and admission rules: `naive` (fine-tune after every stage, keep
everything) and `replay` (rehearse all previously trained tasks, keep everything). 1500 steps
per attempt, batch 128, as in P1-SEQ. Seeds 42, 123, 456.

## 5. Exit criteria

* All seven decision types implemented with explanations, evidence and policy label; log
  append-only and hash-chained (tested).
* Eligibility: rejected and quarantined records never reach learning; non-train data refused
  (tested).
* Skill update decisions: re-verification, deprecation, re-extraction (tested).
* Parameter update decisions and rollback: restore verified bit-identical (tested).
* `controlled` runs end to end for 3 seeds and 3 modes.
