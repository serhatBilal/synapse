"""Command line interface.

synapse env-check [--device auto|cuda|cpu]
synapse run CONFIG.yaml [--set key.path=value ...]
synapse resume RUN_DIR
synapse reproduce RUN_DIR
"""

from __future__ import annotations

import os

# Must be set before anything initialises CUDA for cuBLAS determinism.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import argparse
import json
import sys
from pathlib import Path

from synapse.core.logging import configure_console


def _print_results(results: list) -> None:  # type: ignore[type-arg]
    for r in results:
        print(
            json.dumps(
                {
                    "run_id": r.run_id,
                    "status": r.status,
                    "run_dir": str(r.run_dir),
                    "summary": r.summary,
                },
                default=str,
            )
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="synapse")
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env-check", help="validate GPU/PyTorch/determinism")
    p_env.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])

    p_run = sub.add_parser("run", help="run an experiment config")
    p_run.add_argument("config", type=Path)
    p_run.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")

    p_res = sub.add_parser("resume", help="resume an interrupted run in place")
    p_res.add_argument("run_dir", type=Path)

    p_rep = sub.add_parser("reproduce", help="re-run a run from its stored config and seed")
    p_rep.add_argument("run_dir", type=Path)

    p_report = sub.add_parser("report", help="aggregate finished runs into a markdown report")
    p_report.add_argument("dirs", type=Path, nargs="+")
    p_report.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    configure_console()

    if args.command == "env-check":
        from synapse.diagnostics import run_env_check

        ok, report = run_env_check(args.device)
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in ("device", "checks", "matmul_tflops", "passed", "report_path")
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    if args.command == "report":
        from synapse.evaluation.report import write_report

        print(write_report(args.dirs, args.out))
        return 0

    from synapse.experiments import runner

    if args.command == "run":
        from synapse.core.config import load_config

        _print_results(runner.run_experiment(load_config(args.config, args.overrides)))
    elif args.command == "resume":
        _print_results([runner.resume_run(args.run_dir)])
    elif args.command == "reproduce":
        _print_results(runner.reproduce_run(args.run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
