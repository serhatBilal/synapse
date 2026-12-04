"""Continual-learning metrics and cross-seed aggregation.

Accuracy matrix convention: ``R`` has shape (T + 1, T). Row 0 holds the accuracies of the
model *before any training* (the reference b_j for forward transfer); row i (1..T) holds them
after training on task i. Column j is task j (0-based). Definitions:

* ACC (Lopez-Paz & Ranzato, 2017): mean_j R[T, j]
* BWT (Lopez-Paz & Ranzato, 2017): mean_{j<T-1} (R[T, j] - R[j+1, j])
* FWT (Lopez-Paz & Ranzato, 2017): mean_{j>0} (R[j, j] - R[0, j]), i.e. accuracy on task j
  after training on tasks < j, minus the untrained model's accuracy
* Forgetting (Chaudhry et al., 2018): f_j = max_{l in 1..T-1} R[l, j] - R[T, j] for j < T-1;
  reported as the mean over j
* Learning accuracy: mean_j R[j+1, j], accuracy right after learning each task

The literature indexes tasks from 1; the formulas above are the same definitions with 0-based
columns. Bibliographic details are tracked in RESEARCH_NOTES.md.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats


def continual_metrics(r: np.ndarray) -> dict[str, float]:
    r = np.asarray(r, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != r.shape[1] + 1:
        raise ValueError(f"R must have shape (T+1, T), got {r.shape}")
    t = r.shape[1]
    final = r[t]
    out = {
        "acc": float(final.mean()),
        "learning_acc": float(np.mean([r[j + 1, j] for j in range(t)])),
    }
    if t > 1:
        out["bwt"] = float(np.mean([final[j] - r[j + 1, j] for j in range(t - 1)]))
        out["fwt"] = float(np.mean([r[j, j] - r[0, j] for j in range(1, t)]))
        out["forgetting"] = float(np.mean([r[1:t, j].max() - final[j] for j in range(t - 1)]))
    else:
        out.update(bwt=math.nan, fwt=math.nan, forgetting=math.nan)
    return out


def aggregate(values: Sequence[float], confidence: float = 0.95) -> dict[str, float]:
    """Mean, sample std and a two-sided t confidence interval over seeds.

    With n=3 seeds the t critical value is 4.30, so intervals are wide. Reports should show
    the per-seed values as well and must not present overlapping intervals as differences.
    """
    x = np.asarray([v for v in values if not math.isnan(v)], dtype=np.float64)
    n = len(x)
    if n == 0:
        return {"mean": math.nan, "std": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n": 0}
    mean = float(x.mean())
    if n == 1:
        return {"mean": mean, "std": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n": 1}
    std = float(x.std(ddof=1))
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1)) * std / math.sqrt(n)
    return {"mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half, "n": n}


def steps_to_threshold(curve: Sequence[tuple[int, float]], threshold: float) -> int | None:
    """First step at which the metric reaches ``threshold`` (sample-efficiency measure)."""
    for step, value in curve:
        if value >= threshold:
            return step
    return None


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (well-behaved at k=0 and k=n)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be in [0, n]")
    z = float(stats.norm.ppf(0.5 + confidence / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
