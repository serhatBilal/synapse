# Research Notes

## Literature

Status: the systematic review required by `synapse.md` §13 has **not been done yet**. The
entries below are the methods Phase 1 uses as baselines or metric definitions. Bibliographic
details come from memory and are marked *unverified* until checked against the source.
Contribution, limitations and relevance fields will be filled in as each paper is read.

| Paper | Authors | Venue, year | Source | Used for | Verified |
|---|---|---|---|---|---|
| Overcoming catastrophic forgetting in neural networks | Kirkpatrick et al. | PNAS, 2017 | doi:10.1073/pnas.1611835114 | EWC baseline | no |
| Gradient Episodic Memory for Continual Learning | Lopez-Paz, Ranzato | NeurIPS, 2017 | arXiv:1706.08840 | ACC/BWT/FWT definitions; GEM | no |
| Riemannian Walk for Incremental Learning | Chaudhry et al. | ECCV, 2018 | arXiv:1801.10112 | forgetting measure | no |
| Efficient Lifelong Learning with A-GEM | Chaudhry et al. | ICLR, 2019 | arXiv:1812.00420 | A-GEM baseline | no |
| Continual Learning Through Synaptic Intelligence | Zenke, Poole, Ganguli | ICML, 2017 | arXiv:1703.04200 | SI baseline | no |
| Limitations of the Empirical Fisher Approximation for Natural Gradient Descent | Kunstner, Balles, Hennig | NeurIPS, 2019 | arXiv:1905.12558 | possible explanation of the P1-SEQ EWC result | no |
| In-context Learning and Induction Heads | Olsson et al. | Transformer Circuits Thread, 2022 | transformer-circuits.pub | the lookup task requires induction-head-like circuits; abrupt transitions seen in P1 | no |

## Hypotheses (untested)

- H-EXT (from P2-COLLECT): an external skill library solves held-out compositions and longer
  inputs on which the network fails, but only because its hypothesis space (string primitives)
  encodes the task structure. EXP-001 needs a condition that controls for this prior, e.g. a
  primitive set that does not contain the generator ops, or skills that must be composed from
  learned rather than given primitives.

- H-DT (dual timescale, `synapse.md` §7): fast isolated parameters followed by validated slow
  consolidation improve the retention/transfer trade-off compared with replay or EWC alone.
  Requires Phase 1 baselines first.

## Observations from Phase 1 that motivate hypotheses

- Abrupt, seed-dependent transitions (geom at ~2000 steps in multitask; shift and fib succeed in
  some seeds and not others) suggest that "sample efficiency" must be reported as a distribution
  over seeds, not a mean.
- arith is learned alone but not in a 14-task mixture at the same budget (P1-CTRL). Hypothesis
  to test: gradient conflict between task families delays or prevents rule formation. Measure
  per-task gradient cosine similarity during multitask training before proposing any method.
- EWC with the empirical Fisher gave no protection when old tasks were fit to near-zero loss.
  Relevant to the dual-timescale hypothesis (H-DT): consolidation strength cannot be read off
  the empirical Fisher alone in this regime.

## Observations from Phase 3

- LoRA on Qwen2.5-0.5B raised exact match on held-out examples of trained tasks (test mean
  0.08 → 0.44), but the two untrained compositions of trained primitives stayed at ≈ 0 and
  length generalisation was partial (P3-ADAPT). Adaptation here fits task distributions; it
  is not a general capability. Hypothesis to test in Phase 5: skills stored as verified
  programs (Phase 2 DSL) compose where adapted weights do not.
- The pretrained model's few-shot ability on these tasks is low (P3-PROBE, mean EM ≈ 0.1), so
  most of the measured competence after adaptation is learned during adaptation, not elicited.

## Observations from Phase 4

- With transparent rules the controller recovers from a harmful update (rollback) and stops
  using the strategy that caused it; on the P4-CTRL stream its retention equals rehearsal's,
  because its fallback is rehearsal from admitted experience (P4-CTRL). The open question for a
  learned controller (spec §4.3) is whether it can choose strategies *before* paying for a
  harmful attempt, e.g. from interference predicted by gradient similarity (see the Phase 1
  hypothesis on gradient conflict).
- The admission gate is only as good as the verifier: mislabelled splits are caught by
  construction. Sources whose errors the verifier cannot detect (e.g. wrong but plausible
  feedback without a reference solver) are untested.
