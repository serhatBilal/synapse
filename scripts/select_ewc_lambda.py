"""Select the EWC lambda from tuning runs, using validation data only.

Criterion: mean over tasks of the final *validation* exact match (the last point of each
val curve, i.e. after the whole sequence). Test data is never read. Tuning runs use a seed
that is excluded from the reported seeds.

Usage: python scripts/select_ewc_lambda.py runs/<tuning_name>
Prints the selected lambda on the last line.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml


def main(root: Path) -> None:
    scores: dict[float, float] = {}
    for summary_path in sorted(root.rglob("summary.json")):
        summary = json.loads(summary_path.read_text())
        if summary["status"] != "completed":
            continue
        cfg = yaml.safe_load((summary_path.parent / "config.yaml").read_text())
        lam = float(cfg["params"]["ewc_lambda"])
        curves = summary["summary"]["val_curves"]
        final_val = [curve[-1][1] for curve in curves.values()]
        scores[lam] = sum(final_val) / len(final_val)
    if not scores:
        raise SystemExit(f"no completed tuning runs under {root}")
    for lam, score in sorted(scores.items()):
        print(f"lambda={lam:g}  mean final val exact match={score:.4f}", file=sys.stderr)
    best = max(scores, key=lambda k: (scores[k], -k))  # ties -> smaller lambda
    print(f"{best:g}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
