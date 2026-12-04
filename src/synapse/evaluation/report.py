"""Cross-run reports: aggregate finished runs over seeds into markdown tables and figures.

Reads only files written by the runner (``summary.json``, ``run.json``, ``config.yaml``), so a
report can be regenerated at any time without re-running anything. Per-seed values are always
shown next to mean ± std and the 95% t-interval, because with 3 seeds the intervals are wide.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from synapse.evaluation.metrics import aggregate

# Reference palette (dataviz skill, light mode): fixed categorical order, sequential blue.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]

SEQ_METRICS = ("acc", "learning_acc", "bwt", "fwt", "forgetting")
DECISION_COLUMNS = ("STORE", "REJECT", "EXTRACT", "UPDATE", "ADAPT", "CONSOLIDATE", "ROLLBACK")


@dataclass
class RunRecord:
    run_dir: Path
    name: str
    experiment: str
    seed: int
    status: str
    summary: dict[str, Any]


def collect_runs(paths: Iterable[Path]) -> list[RunRecord]:
    records = []
    for root in paths:
        for summary_path in sorted(Path(root).rglob("summary.json")):
            run_dir = summary_path.parent
            if not (run_dir / "run.json").is_file():
                continue
            info = json.loads((run_dir / "run.json").read_text())
            summary = json.loads(summary_path.read_text())
            records.append(
                RunRecord(
                    run_dir=run_dir,
                    name=run_dir.parent.parent.name,
                    experiment=info["experiment"],
                    seed=int(info["seed"]),
                    status=summary["status"],
                    summary=summary.get("summary") or {},
                )
            )
    return records


def _fmt(agg: dict[str, float], per_seed: Sequence[float]) -> list[str]:
    seeds = ", ".join(f"{v:.3f}" for v in per_seed)
    if agg["n"] < 2:
        return [f"{agg['mean']:.3f}", "", seeds]
    return [
        f"{agg['mean']:.3f} ± {agg['std']:.3f}",
        f"[{agg['ci_low']:.3f}, {agg['ci_high']:.3f}]",
        seeds,
    ]


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def sequential_report(records: Sequence[RunRecord], out_dir: Path, prefix: str) -> str:
    runs = [r for r in records if r.experiment == "sequential" and r.status == "completed"]
    if not runs:
        return ""
    by_method: dict[str, list[RunRecord]] = defaultdict(list)
    for r in runs:
        by_method[r.summary["method"]].append(r)
    order: list[str] = [
        m for m in ("naive", "replay", "ewc", "joint", "independent") if m in by_method
    ]
    order += sorted(set(by_method) - set(order))
    tasks = runs[0].summary["tasks"]
    if any(r.summary["tasks"] != tasks for r in runs):
        raise ValueError("runs use different task sequences; report them separately")

    lines = ["## Sequential learning", "", f"Task sequence: {' → '.join(tasks)}", ""]
    lines += [
        "Metrics on the **test** split, exact match. ACC: final mean accuracy. "
        "Learning acc: accuracy right after learning each task. BWT: backward transfer "
        "(negative = forgetting). FWT: forward transfer vs. the untrained model. "
        "Forgetting: mean drop from best to final accuracy.",
        "",
        "| method | metric | mean ± std | 95% CI | per seed |",
        "|---|---|---|---|---|",
    ]
    for method in order:
        rs = sorted(by_method[method], key=lambda r: r.seed)
        for metric in SEQ_METRICS:
            vals = [float(r.summary["metrics"][metric]) for r in rs]
            lines.append(
                f"| {method} | {metric} | " + " | ".join(_fmt(aggregate(vals), vals)) + " |"
            )
    lines.append("")
    seeds = sorted({r.seed for r in runs})
    lines.append(f"Seeds: {seeds}. Runs: {len(runs)}.")
    lines.append("")

    # Mean accuracy matrices
    n = len(order)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n + 0.6, 3.0), squeeze=False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    for ax, method in zip(axes[0], order, strict=True):
        mean_r = np.mean(
            [np.asarray(r.summary["R_exact_match"]) for r in by_method[method]], axis=0
        )
        ax.imshow(mean_r, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for i in range(mean_r.shape[0]):
            for j in range(mean_r.shape[1]):
                v = mean_r[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if v > 0.55 else INK,
                )
        ax.set_title(method, fontsize=9, color=INK)
        ax.set_xticks(
            range(len(tasks)),
            [t.split("/")[-1] for t in tasks],
            rotation=45,
            ha="right",
            fontsize=7,
            color=INK_2,
        )
        ax.set_yticks(
            range(mean_r.shape[0]),
            ["init", *[f"after {k}" for k in range(1, len(tasks) + 1)]],
            fontsize=7,
            color=INK_2,
        )
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(
        "Test exact match after each stage (mean over seeds); rows = stage, columns = task",
        fontsize=9,
        color=INK,
    )
    fig.tight_layout()
    path = out_dir / f"{prefix}_sequential_R.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    lines += [f"![accuracy matrices]({path.name})", ""]

    # Retention curves (val split) for each method, mean over seeds
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 2.8), squeeze=False, sharey=True)
    for ax, method in zip(axes[0], order, strict=True):
        rs = by_method[method]
        for k, task in enumerate(tasks):
            curves = [r.summary["val_curves"][f"val/{task}"] for r in rs]
            steps = [s for s, _ in curves[0]]
            mean_curve = np.mean([[v for _, v in c] for c in curves], axis=0)
            ax.plot(
                steps,
                mean_curve,
                color=SERIES[k % len(SERIES)],
                linewidth=1.6,
                label=task.split("/")[-1],
            )
        stage_len = rs[0].summary["val_curves"][f"val/{tasks[0]}"][-1][0] / len(tasks)
        for b in range(1, len(tasks)):
            ax.axvline(b * stage_len, color=AXIS, linewidth=0.8, linestyle=":")
        ax.set_title(method, fontsize=9, color=INK)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("training step", fontsize=8, color=INK_2)
        _style(ax)
    axes[0][0].set_ylabel("val exact match", fontsize=8, color=INK_2)
    axes[0][-1].legend(
        fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), labelcolor=INK_2
    )
    fig.tight_layout()
    path = out_dir / f"{prefix}_sequential_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    lines += [
        f"![retention curves]({path.name})",
        "",
        "Validation exact match during training (mean over seeds); dotted lines mark task "
        "switches. For `independent`, curves follow the model currently being trained; earlier "
        "tasks are kept by their own models, so their drop in this figure is not forgetting "
        "(see the accuracy matrix).",
        "",
    ]
    return "\n".join(lines)


def multitask_report(records: Sequence[RunRecord]) -> str:
    runs = [r for r in records if r.experiment == "multitask" and r.status == "completed"]
    if not runs:
        return ""
    by_name: dict[str, list[RunRecord]] = defaultdict(list)
    for r in runs:
        by_name[r.name].append(r)
    lines = ["## Multitask generalisation", ""]
    for name, rs in sorted(by_name.items()):
        rs = sorted(rs, key=lambda r: r.seed)
        lines += [
            f"### {name}",
            "",
            "| eval set | exact match (mean ± std) | 95% CI | per seed |",
            "|---|---|---|---|",
        ]
        for set_name in rs[0].summary["final"]:
            vals = [float(r.summary["final"][set_name]["exact_match"]) for r in rs]
            lines.append(f"| {set_name} | " + " | ".join(_fmt(aggregate(vals), vals)) + " |")
        lines.append("")
    return "\n".join(lines)


def collect_report(records: Sequence[RunRecord]) -> str:
    """Phase 2 ``collect`` runs: store contents, model performance, skill outcomes."""
    runs = [r for r in records if r.experiment == "collect" and r.status == "completed"]
    if not runs:
        return ""
    by_name: dict[str, list[RunRecord]] = defaultdict(list)
    for r in runs:
        by_name[r.name].append(r)
    lines = ["## Experience collection (Phase 2)", ""]
    for name, rs in sorted(by_name.items()):
        rs = sorted(rs, key=lambda r: r.seed)
        seeds = ", ".join(str(r.seed) for r in rs)
        lines += [
            f"### {name}",
            "",
            f"Seeds: {seeds}. Model: `{rs[0].summary['model']['name']}`.",
            "",
            "| store table | rows per seed |",
            "|---|---|",
        ]
        for table in rs[0].summary["store_counts"]:
            counts = ", ".join(str(r.summary["store_counts"][table]) for r in rs)
            lines.append(f"| {table} | {counts} |")
        if "exact_match" in next(iter(rs[0].summary["collection"].values())):
            lines += [
                "",
                "Model exact match from verified experiences (greedy decoding; checked equal to "
                "the teacher-forced evaluator on the same examples):",
                "",
                "| split/task | mean ± std | 95% CI | per seed |",
                "|---|---|---|---|",
            ]
            for key in rs[0].summary["collection"]:
                if key.startswith(("train/", "val/")):
                    continue
                vals = [float(r.summary["collection"][key]["exact_match"]) for r in rs]
                lines.append(f"| {key} | " + " | ".join(_fmt(aggregate(vals), vals)) + " |")
        if rs[0].summary.get("skills"):
            lines += [
                "",
                "Skills induced from train-split experiences, validated on val; test and "
                "test_length are reported only. Status per seed:",
                "",
                "| task | candidate | status | val | test | test_length acc. | note |",
                "|---|---|---|---|---|---|---|",
            ]
            for task, entry in rs[0].summary["skills"].items():
                for i, sk in enumerate(entry["skills"]):
                    per = [r.summary["skills"][task]["skills"][i] for r in rs]
                    status = ", ".join(p["status"] for p in per)
                    val = ", ".join(p["val"] for p in per)
                    test = ", ".join(str(p.get("test", "-")) for p in per)
                    tl = ", ".join(
                        f"{p['test_length_accuracy']:.2f}" if "test_length_accuracy" in p else "-"
                        for p in per
                    )
                    passed_val = all(p["val"].split("/")[0] == p["val"].split("/")[1] for p in per)
                    note = (
                        "redundant: equivalent to the approved candidate"
                        if passed_val and all(p["status"] == "rejected" for p in per)
                        else ""
                    )
                    cand = sk["name"].split(":= ", 1)[1]
                    lines.append(f"| {task} | {cand} | {status} | {val} | {test} | {tl} | {note} |")
        lines.append("")
    return "\n".join(lines)


def probe_report(records: Sequence[RunRecord]) -> str:
    """Phase 3 ``fm_probe`` runs: one row per model and precision."""
    runs = [r for r in records if r.experiment == "fm_probe" and r.status == "completed"]
    if not runs:
        return ""
    lines = [
        "## Foundation-model selection probe (Phase 3)",
        "",
        "Memory is peak allocated by PyTorch (MiB). Exact match: 3-shot, val split, base model, "
        "mean over tasks.",
        "",
        "| model/precision | loaded | eval peak | long-prompt peak | LoRA train peak | "
        "s/step | gen tok/s | mean EM | agree w/ fp32 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(runs, key=lambda r: r.run_dir.name):
        for key, row in r.summary["probe"].items():
            if "error" in row:
                lines.append(f"| {key} | {row['error'].split(':')[0]} | | | | | | | |")
                continue
            agree = row.get("agreement_with_fp32")
            lines.append(
                f"| {key} | {row['mem_loaded_mib']} | {row['mem_peak_eval_mib']} | "
                f"{row['mem_peak_long_prompt_mib']} | {row['mem_peak_train_mib']} | "
                f"{row['train_s_per_step']} | {row['gen_tokens_per_s']} | "
                f"{row['mean_exact_match']:.3f} | {'' if agree is None else f'{agree:.3f}'} |"
            )
    lines.append("")
    return "\n".join(lines)


def fm_adapt_report(records: Sequence[RunRecord]) -> str:
    """Phase 3 ``fm_adapt`` runs: base vs adapted exact match on the same prompts."""
    runs = [r for r in records if r.experiment == "fm_adapt" and r.status == "completed"]
    if not runs:
        return ""
    by_name: dict[str, list[RunRecord]] = defaultdict(list)
    for r in runs:
        by_name[r.name].append(r)
    lines = ["## Foundation model: base vs LoRA-adapted (Phase 3)", ""]
    for name, rs in sorted(by_name.items()):
        rs = sorted(rs, key=lambda r: r.seed)
        m = rs[0].summary["model"]
        lines += [
            f"### {name}",
            "",
            f"Model `{m['repo']}` ({m['precision']}), seeds {', '.join(str(r.seed) for r in rs)}.",
            "",
            "| seed | adapter params | steps | loss first → last | train peak MiB | "
            "base unchanged | adapter-off = base |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rs:
            a, c = r.summary["adapter"], r.summary["consistency"]
            lines.append(
                f"| {r.seed} | {a['trainable_params']} | {a['steps']} | "
                f"{a['loss_first']:.3f} → {a['loss_last']:.3f} | "
                f"{'-' if a['peak_mib'] is None else round(a['peak_mib'])} | "
                f"{a['base_unchanged']} | {c['adapter_off_matches_base']} "
                f"({c['prompts_checked']} prompts) |"
            )
        res0 = rs[0].summary["results"]
        groups: dict[str, list[str]] = defaultdict(list)
        for key, v in res0.items():
            split = key.split("/", 1)[0]
            groups[f"{'trained' if v['trained'] else 'untrained'} tasks, {split}"].append(key)
        lines += [
            "",
            "Mean exact match over task groups (each seed averages its tasks first):",
            "",
            "| group | tasks | base | adapted | delta | delta per seed |",
            "|---|---|---|---|---|---|",
        ]
        for group, keys in sorted(groups.items()):
            base = [float(np.mean([r.summary["results"][k]["base"] for k in keys])) for r in rs]
            ad = [float(np.mean([r.summary["results"][k]["adapted"] for k in keys])) for r in rs]
            delta = [b - a for a, b in zip(base, ad, strict=True)]
            fb, fa, fd = (_fmt(aggregate(x), x) for x in (base, ad, delta))
            lines.append(
                f"| {group} | {len(keys)} | {fb[0]} | {fa[0]} | {fd[0]} {fd[1]} | {fd[2]} |"
            )
        lines += [
            "",
            "Per split/task (mean over seeds; parse rate = share of answers in the expected "
            "format):",
            "",
            "| split/task | trained | base | adapted | delta per seed | base parse | "
            "adapted parse |",
            "|---|---|---|---|---|---|---|",
        ]
        for key, v in res0.items():
            vals = [r.summary["results"][key] for r in rs]
            mean = {
                f: float(np.mean([x[f] for x in vals]))
                for f in vals[0]
                if f != "trained" and isinstance(vals[0][f], int | float)
            }
            deltas = ", ".join(f"{x['delta']:+.2f}" for x in vals)
            lines.append(
                f"| {key} | {'yes' if v['trained'] else 'no'} | {mean['base']:.3f} | "
                f"{mean['adapted']:.3f} | {deltas} | {mean['base_parse_rate']:.2f} | "
                f"{mean['adapted_parse_rate']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def controlled_report(records: Sequence[RunRecord]) -> str:
    """Phase 4: controller vs uncontrolled updates (experiment ``controlled``)."""
    runs = [r for r in records if r.experiment == "controlled" and r.status == "completed"]
    if not runs:
        return ""
    by_mode: dict[str, list[RunRecord]] = defaultdict(list)
    for r in runs:
        by_mode[r.summary["mode"]].append(r)
    modes = [m for m in ("controlled", "naive", "replay") if m in by_mode]
    first = sorted(by_mode[modes[0]], key=lambda r: r.seed)[0].summary
    tasks: list[str] = first["tasks"]
    lines = [
        "## Learning controller vs uncontrolled updates (Phase 4)",
        "",
        f"Stream: {' → '.join(first['stream'])}. Test exact match is measured after every "
        "stage for reporting only; decisions use val sets. ACC/BWT/forgetting are computed "
        "on the first pass through the tasks; 'final' is after the whole stream.",
        "",
        "| mode | metric | mean ± std | 95% CI | per seed |",
        "|---|---|---|---|---|",
    ]
    for mode in modes:
        rs = sorted(by_mode[mode], key=lambda r: r.seed)
        rows: list[tuple[str, list[float]]] = []
        if all(r.summary["metrics"] for r in rs):
            for metric in ("acc", "bwt", "forgetting"):
                rows.append((metric, [float(r.summary["metrics"][metric]) for r in rs]))
        rows.append(("final mean test EM", [float(r.summary["final_mean"]) for r in rs]))
        rows.append(("adaptation steps", [float(r.summary["total_adaptation_steps"]) for r in rs]))
        for name, vals in rows:
            cells = _fmt(aggregate(vals), vals)
            if name == "adaptation steps":
                cells = [c.replace(".000", "") for c in cells]
            lines.append(f"| {mode} | {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Final test exact match per task (mean over seeds; per seed in brackets):",
        "",
        "| mode | " + " | ".join(tasks) + " |",
        "|---|" + "---|" * len(tasks),
    ]
    for mode in modes:
        rs = sorted(by_mode[mode], key=lambda r: r.seed)
        cells = []
        for t in tasks:
            vals = [float(r.summary["final_test"][t]) for r in rs]
            cells.append(f"{np.mean(vals):.3f} ({', '.join(f'{v:.2f}' for v in vals)})")
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Decisions per run (per seed):",
        "",
        "| mode | " + " | ".join(DECISION_COLUMNS) + " |",
        "|---|" + "---|" * len(DECISION_COLUMNS),
    ]
    for mode in modes:
        rs = sorted(by_mode[mode], key=lambda r: r.seed)
        cells = [
            ", ".join(str(r.summary["decision_counts"][t]) for r in rs) for t in DECISION_COLUMNS
        ]
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    if "controlled" in by_mode:
        r0 = sorted(by_mode["controlled"], key=lambda r: r.seed)[0]
        lines += [
            "",
            f"Decision log, controlled, seed {r0.seed} (STORE/REJECT of experience batches "
            "omitted):",
            "",
            "| # | decision | rule | explanation |",
            "|---|---|---|---|",
        ]
        for d in r0.summary["decisions"]:
            if d["type"] in ("STORE", "REJECT") and d["rule"].startswith(("store/", "reject/")):
                continue
            text = d["explanation"].replace("|", "/")
            lines.append(f"| {d['seq']} | {d['type']} | `{d['rule']}` | {text} |")
    lines.append("")
    return "\n".join(lines)


def write_report(paths: Sequence[Path], out: Path) -> Path:
    records = collect_runs(paths)
    if not records:
        raise ValueError(f"no runs found under {[str(p) for p in paths]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = [r for r in records if r.status != "completed"]
    parts = [
        "# SYNAPSE experiment report",
        "",
        f"Sources: {', '.join(str(p) for p in paths)}",
        "",
        "Generated from run directories; numbers are measured, not interpreted. "
        "With few seeds, overlapping intervals are not evidence of a difference.",
        "",
    ]
    if failed:
        parts += [
            f"Excluded {len(failed)} non-completed run(s): "
            + ", ".join(str(r.run_dir) for r in failed),
            "",
        ]
    # figure names carry the report name, so several reports can share one directory
    parts += [
        sequential_report(records, out.parent, out.stem),
        multitask_report(records),
        collect_report(records),
        probe_report(records),
        fm_adapt_report(records),
        controlled_report(records),
    ]
    out.write_text("\n".join(p for p in parts if p is not None))
    return out
