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

## Hypotheses (untested)

- H-DT (dual timescale, `synapse.md` §7): fast isolated parameters followed by validated slow
  consolidation improve the retention/transfer trade-off compared with replay or EWC alone.
  Requires Phase 1 baselines first.
