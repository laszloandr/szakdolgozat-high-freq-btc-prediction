"""Command line: `hft run` and `hft runs`. Exit codes: 0 ok, 1 a stage failed, 2 invalid input."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from hft import pipeline
from hft.config import ConfigError, load_config
from hft.runner import RunnerError, execute
from hft.runs import diff_runs, format_diff, format_list, list_runs, show_run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hft", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the pipeline or a section of it")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--from", dest="from_stage", metavar="STAGE", help="first stage to run")
    run.add_argument("--to", dest="to_stage", metavar="STAGE", help="last stage to run")
    run.add_argument("--force", action="store_true", help="recompute even if cached")

    runs = commands.add_parser("runs", help="list, show or compare runs")
    actions = runs.add_subparsers(dest="action", required=True)
    actions.add_parser("list").add_argument("--config", required=True, type=Path)
    show = actions.add_parser("show")
    show.add_argument("run_id", help='a run id, or "latest"')
    show.add_argument("--config", required=True, type=Path)
    diff = actions.add_parser("diff")
    diff.add_argument("a")
    diff.add_argument("b")
    diff.add_argument("--config", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command == "run":
            result = execute(
                cfg,
                pipeline.STAGES,
                from_stage=args.from_stage,
                to_stage=args.to_stage,
                force=args.force,
                config_path=args.config,
                argv=sys.argv if argv is None else ["hft", *argv],
            )
            print(f"run {result.run_id}: {result.status} ({result.run_dir})")
            return 0 if result.status == "succeeded" else 1
        root = cfg.run.data_root
        if args.action == "list":
            print(format_list(list_runs(root)))
        elif args.action == "show":
            print(json.dumps(show_run(root, args.run_id), indent=2, ensure_ascii=False))
        else:
            print(format_diff(diff_runs(root, args.a, args.b)))
        return 0
    except (ConfigError, RunnerError, LookupError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
