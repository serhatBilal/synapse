# SYNAPSE — Phase 2 Plan: Experience and Knowledge System

Status: in progress (started 2026-12-04, after the user decided to move on from Phase 1 and
widen Phase 1 coverage later; see `ROADMAP.md`).

Spec scope (`synapse.md` §14, Phase 2): episodic memory, semantic knowledge storage, experience
validation, skill data model, skill lifecycle, provenance tracking.
Deliverable: *a system that records and organizes verified experience.*

Out of scope here (later phases, by the spec): causal knowledge (needs interventions; Phase 4/6),
the Learning Controller's decisions (Phase 4), foundation-model experiences (Phase 3).

## 1. Design

```
experiments/collect.py ──► neural (inference) ──► tasks
        │                                           ▲
        ├──► experience (records, validation) ──────┤  (reference solvers verify outcomes)
        ├──► knowledge  (store, semantic, skills, programs, induction)
        └──► evaluation (skill evaluation on frozen sets; never trusts the store)
```

* `experience` and `knowledge` import neither `neural` nor any experiment. They hold data about
  models (references by checkpoint id and weights digest), never models.
* One SQLite file per store (stdlib `sqlite3`, no new dependency), with logically separate
  tables: episodic memory (experiences), semantic memory (statements), skill library (skill
  versions + lifecycle events), provenance graph (edges).
* **Append-only.** SQLite triggers reject `UPDATE` and `DELETE` on every table. Revisions,
  status changes and deprecations are new versions that point to what they supersede, so the
  full history of how knowledge was acquired is kept (spec §4.1).
* **Deterministic ids.** An experience id is the SHA-256 of the interaction (timestamp,
  wall-clock cost and the recording run's provenance excluded), so re-running a collection
  reproduces the same ids; each recording run is linked by a `recorded_in` edge.
* **Store per run.** A store lives in the run directory unless configured otherwise, so an
  experiment never reads knowledge it did not create or explicitly import (spec §16: external
  memory must not silently contaminate evaluations).

## 2. Experience records and validation

`Experience` carries the spec §6.4 fields: id, task id/family, split, context, input,
prediction, strategy, actions, tool interactions, outcome, verification, feedback, confidence,
timestamp, model reference, provenance (run, commit, config hash, environment digest, seed,
dataset version), computational cost.

Epistemic distinctions (spec §6.4), explicit in the schema:

| Category | Representation |
|---|---|
| observed fact | `input`, `prediction`, `cost`: what was observed, recorded as-is |
| model-generated hypothesis | `claims` with `source="model"`, status `hypothesis` |
| verified outcome | `verification.status = verified` with `passed` set, by a named verifier |
| unverified claim | `verification.status = unverified` (no verifier available) |
| failed attempt | verified with `passed = false` (`outcome = failure`) |

`ExperienceValidator` (independent of the model): recomputes the expected output with the task's
reference solver, recomputes the split from `(task_id, prompt)` and rejects a mismatch (guards
against mislabelled test data), and checks provenance completeness. Only it can mark an
experience `verified`. Knowledge derivation reads verified experiences only.

## 3. Semantic memory

Typed statements `(subject, predicate, value)` with status (`hypothesis`, `verified`, `refuted`,
`deprecated`), confidence (with interval where statistical), the deriving function and its
version, evidence edges to experiences, and `supersedes`. First derivation rule:
performance statements: "model M has exact match k/n on task T, split S", with a Wilson 95%
interval. A changed value creates a new version; old versions stay.

## 4. Skills

`Skill` has the spec §6.5 fields: id, name, description, preconditions, applicability domain,
required inputs, procedure, expected outputs, validation tests, known failure cases,
confidence, provenance, version, last verification status.

Lifecycle (spec §6.6), enforced as a state machine; each transition is a new immutable version
plus an event with reason and evidence:

```
candidate ──validate──► validated ──approve──► approved ──deprecate──► deprecated
    │                       │                      │
    └──reject──► rejected ◄─┘                      └──revise──► (new candidate version)
```

First candidate source: a deterministic inducer for the `transform`/`compose` families. It
enumerates programs over a fixed set of string primitives (depth ≤ 2), keeps those consistent
with every **train-split, verified** experience of a task, and proposes them as candidates.
Validation runs each candidate on fresh **val-split** examples from the task generator; test
examples are only used for the final report. The primitives are implemented separately from
the task generators, so validation checks the skill against an independent solver.

This inducer is a hand-specified hypothesis space, a baseline, not a learning claim: it finds
`reverse` because `reverse` is a primitive. Sequence and induction families get no inducer yet.

## 5. Provenance

Edges between nodes `experience:<id>`, `statement:<id>@<v>`, `skill:<id>@<v>`,
`checkpoint:<id>`, `run:<id>`. `trace(node)` returns the derivation graph down to the
checkpoints and runs that produced the evidence.

## 6. Deliverable experiment `collect`

Loads a model from a completed run (checkpoint verified by SHA-256), or no model
(observation-only experiences). For each task and split: greedy-decode, record, validate,
store; derive performance statements; induce, validate and approve/reject skills; report.
Greedy decoding is implemented for both models; for the Transformer the test suite checks that
greedy exact match equals teacher-forced exact match (Phase 1 design decision 7).

## 7. Exit criteria

* All tables append-only (tested); deterministic ids; collection reproducible (same content).
* Validator rejects split-mislabelled and inconsistent records; verification uses reference
  solvers only.
* Lifecycle transitions outside the state machine are rejected; history is complete.
* Skill induction refuses non-train experiences; validation uses val only.
* `trace` reaches the checkpoint and run for every statement and skill.
* `collect` runs end to end on the Phase 1 Transformer checkpoint for 3 seeds.
