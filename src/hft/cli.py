"""Command line: `hft run`, `hft runs`, `hft ingest`, `hft bench-data`, `hft bench-chunks`,
`hft bench-threads`, `hft pilot-window`, `hft pilot-horizon` and `hft pilot-report`.

Exit codes: 0 ok, 1 a stage or day failed (or the run stopped), 2 invalid input.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from hft import pipeline
from hft.config import ConfigError, load_config
from hft.data import ingest
from hft.data.store import PeriodError
from hft.datasets.bench import run_bench
from hft.datasets.chunk_bench import run_chunk_bench
from hft.datasets.thread_bench import run_thread_bench
from hft.runner import RunnerError, execute
from hft.runs import diff_runs, format_diff, format_list, list_runs, show_run
from hft.train.pilot import redo_report, run_pilot
from hft.train.pilot_horizon import run_horizon_pilot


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

    bench = commands.add_parser(
        "bench-data", help="data-path throughput of the windowed dataset (a tracked run)"
    )
    bench.add_argument("--config", required=True, type=Path)
    chunked = commands.add_parser(
        "bench-chunks",
        help="chunked shuffle read by memmap, preload or prefetch (a tracked run)",
    )
    chunked.add_argument("--config", required=True, type=Path)
    threaded = commands.add_parser(
        "bench-threads",
        help="batch preparation on 1, 2, 4, 8 threads over preloaded chunks (a tracked run)",
    )
    threaded.add_argument("--config", required=True, type=Path)
    pilot = commands.add_parser(
        "pilot-window", help="lookback against resolution: four DeepLOBs (a tracked run, hours)"
    )
    pilot.add_argument("--config", required=True, type=Path)
    pilot.add_argument(
        "--rehearse", action="store_true", help="time a few steps and project the run (minutes)"
    )
    ahead = commands.add_parser(
        "pilot-horizon",
        help="one DeepLOB per horizon against simple signals (a tracked run, hours)",
    )
    ahead.add_argument("--config", required=True, type=Path)
    ahead.add_argument(
        "--rehearse", action="store_true", help="time one horizon and project the run (minutes)"
    )
    again = commands.add_parser(
        "pilot-report", help="analyse a pilot's stored predictions again, without training"
    )
    again.add_argument("run_id")
    again.add_argument("--config", required=True, type=Path)

    ing = commands.add_parser("ingest", help="order book days: download, convert, verify, cleanup")
    steps = ing.add_subparsers(dest="action", required=True)
    loop = steps.add_parser("run", help="download -> convert -> verify -> cleanup, day by day")
    loop.add_argument("--config", required=True, type=Path)
    loop.add_argument(
        "--cleanup-dry-run", action="store_true", help="report raw files instead of deleting"
    )
    for name in ("download", "convert", "verify"):
        one = steps.add_parser(name, help=f"{name} one day")
        one.add_argument("--config", required=True, type=Path)
        one.add_argument("--date", required=True, type=date.fromisoformat)
    clean = steps.add_parser("cleanup", help="delete verified raw files (one day or all)")
    clean.add_argument("--config", required=True, type=Path)
    clean.add_argument("--date", type=date.fromisoformat)
    clean.add_argument("--dry-run", action="store_true")
    report = steps.add_parser("report", help="per-day status from the manifests")
    report.add_argument("--config", required=True, type=Path)
    return parser


def _ingest(args: argparse.Namespace, argv: list[str]) -> int:
    cfg = load_config(args.config)
    if args.action == "report":
        store = ingest.Store(cfg.run.data_root, ingest.ingest_config(cfg))
        print("\n".join(ingest.report_lines(store)))
        return 0
    if args.action == "run":
        result = ingest.run_ingest(
            cfg, cleanup_dry_run=args.cleanup_dry_run, config_path=args.config, argv=argv
        )
    else:
        result = ingest.run_component(
            cfg,
            args.action,
            day=args.date,
            dry_run=getattr(args, "dry_run", False),
            config_path=args.config,
            argv=argv,
        )
    print(f"run {result.run_id}: {result.status} ({result.run_dir})")
    return 0 if result.status == "succeeded" else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    full_argv = sys.argv if argv is None else ["hft", *argv]
    try:
        if args.command == "ingest":
            return _ingest(args, full_argv)
        cfg = load_config(args.config)
        benches = {
            "bench-data": run_bench,
            "bench-chunks": run_chunk_bench,
            "bench-threads": run_thread_bench,
        }
        if args.command in benches:
            bench = benches[args.command]
            result = bench(cfg, config_path=args.config, argv=full_argv)
            print(f"run {result.run_id}: {result.status} ({result.run_dir})")
            return 0 if result.status == "succeeded" else 1
        if args.command == "pilot-window":
            result = run_pilot(cfg, rehearse=args.rehearse, config_path=args.config, argv=full_argv)
            print(f"run {result.run_id}: {result.status} ({result.run_dir})")
            return 0 if result.status == "succeeded" else 1
        if args.command == "pilot-horizon":
            result = run_horizon_pilot(
                cfg, rehearse=args.rehearse, config_path=args.config, argv=full_argv
            )
            print(f"run {result.run_id}: {result.status} ({result.run_dir})")
            return 0 if result.status == "succeeded" else 1
        if args.command == "pilot-report":
            print(redo_report(cfg, args.run_id) / "report.md")
            return 0
        if args.command == "run":
            result = execute(
                cfg,
                pipeline.STAGES,
                from_stage=args.from_stage,
                to_stage=args.to_stage,
                force=args.force,
                config_path=args.config,
                argv=full_argv,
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
    except (ConfigError, RunnerError, LookupError, PeriodError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
