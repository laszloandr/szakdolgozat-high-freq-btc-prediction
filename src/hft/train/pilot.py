"""`hft pilot-window`: lookback against resolution, before the ablation (ADR 0006 A1–A5).

A tracked run of kind `pilot`. The baselines first, then seed by seed the four variants, each in a
process of its own while this one samples memory. A seed is complete before the next begins, so a
run that stops early still compares all four variants. Written to the run directory:

- `baselines/baselines.parquet`, `settings/<seed>-<variant>/predictions.parquet` (the dense val
  points of the last epoch, raw logits included), `epoch_N.parquet`, `model.pt`, `result.json`;
- `code/hft/`: the source as it was at the start. Every process imports this copy, so an edit during
  the hours of the run cannot give two variants different code, and an uncommitted tree stays
  reconstructable;
- `metrics.json`: the settings so far, with times and memory;
- `analysis/`: the report (`hft.eval.pilot_report`), which `hft pilot-report` can redo from the
  stored predictions with another `evaluation` section.

`--rehearse` times a few steps of every variant and projects the whole run; it trains nothing.
"""

import json
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from hft.config import Config, to_plain
from hft.datasets.bench import WARMUP_READ, cache_dirs, hardware
from hft.datasets.chunk_bench import measure_in_subprocess
from hft.device import get_device
from hft.eval import horizon_report, pilot_report
from hft.runner import RunnerError, RunResult
from hft.runner.record import OpenRun, finish_run, start_run, write_json
from hft.sections.pilot import VARIANTS

WORKER = "hft.train.pilot_worker"
PACKAGE = Path(__file__).parents[1]


def tracked(
    cfg: Config,
    kind: str,
    body: Callable[[OpenRun, dict[str, Any]], None],
    *,
    inputs: list[dict[str, Any]],
    partitions: dict[str, str],
    config_path: Path | None,
    argv: Sequence[str] | None,
) -> RunResult:
    """`body` as a tracked run: its record, a copy of the code for its processes, and
    `metrics.json`, which `body` fills, whatever happens."""
    run = start_run(
        cfg,
        kind=kind,
        pipeline=[],
        device=get_device(cfg.pilot.device),
        config_path=config_path,
        argv=argv,
        extra={"partitions_read": partitions},
    )
    run.record["inputs"] = inputs
    shutil.copytree(
        PACKAGE, run.run_dir / "code" / "hft", ignore=shutil.ignore_patterns("__pycache__")
    )
    started, status = time.monotonic(), "aborted"
    metrics: dict[str, Any] = {
        "kind": kind,
        "status": "running",
        "hardware": hardware(cfg.run.data_root),
        "settings": [],
    }
    try:
        body(run, metrics)
        status = "succeeded"
    except Exception as exc:
        status = "failed"
        run.record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        run.log.exception("pilot failed")
    finally:
        write_json(run.run_dir / "metrics.json", metrics | {"status": status})
        finish_run(run, status, time.monotonic() - started)
    return RunResult(run_id=run.run_id, status=status, run_dir=run.run_dir)


def run_pilot(
    cfg: Config,
    *,
    rehearse: bool = False,
    config_path: Path | None = None,
    argv: Sequence[str] | None = None,
) -> RunResult:
    if cfg.pilot is None or cfg.evaluation is None or cfg.dataset is None:
        raise RunnerError("hft pilot-window needs the dataset, pilot and evaluation sections")
    dirs = cache_dirs(cfg)
    request = {
        "config": to_plain(cfg),
        "feature_dir": str(dirs["features"]),
        "label_dir": str(dirs["labels"]),
    }

    def body(run: OpenRun, metrics: dict[str, Any]) -> None:
        if rehearse:
            _rehearse(cfg, run, request, metrics)
        else:
            _train(cfg, run, request, metrics)
            out = pilot_report.analyse(run.run_dir, cfg)
            run.log.info("report: %s", out / "report.md")

    return tracked(
        cfg,
        "pilot-rehearsal" if rehearse else "pilot",
        body,
        inputs=[{"stage": n, "key": d.name} for n, d in dirs.items()],
        partitions=partitions_read(rehearse),
        config_path=config_path,
        argv=argv,
    )


def partitions_read(rehearse: bool) -> dict[str, str]:
    return {
        "train": "cache values and labels: the training samples",
        "warmup": WARMUP_READ,
        "val": "cache values and labels: a few predictions, for their speed"
        if rehearse
        else "cache values and labels: predictions, their scores, and the cut-offs of imbalance_l1",
        "embargo": "per-day statistics only: the causal z-score of the first val days",
    }


def seed_by_seed(
    run: OpenRun,
    metrics: dict[str, Any],
    seeds: Sequence[int],
    max_hours: float,
    settings: dict[str, dict[str, Any]],
    started: float,
) -> None:
    """Every setting (name -> its request) with one seed, then with the next. A seed is complete
    before the next begins, and none begins that would not fit into `max_hours`."""
    log, longest = run.log, 0.0
    metrics["settings_expected"] = len(seeds) * len(settings)
    metrics["seeds_done"] = []
    for seed in seeds:
        block = time.monotonic()
        if metrics["seeds_done"] and block - started + longest > 3600 * max_hours:
            metrics["stopped_early"] = f"seed {seed} would not fit into {max_hours} hours"
            log.warning("%s", metrics["stopped_early"])
            break
        for name, request in settings.items():
            log.info("seed %d, %s", seed, name)
            result, system = measure_in_subprocess(
                run.run_dir / "settings" / f"{seed}-{name}",
                request | {"kind": "train", "seed": seed},
                WORKER,
                run.run_dir / "code",
            )
            metrics["settings"].append(result | {"name": name, "system": system})
            last = result["epochs"][-1]
            log.info(
                "  %.1f min, val log-loss %s, footprint %.1f GB, pressure %s",
                result["elapsed_s"] / 60,
                " ".join(f"{e['val_log_loss']:.4f}" for e in result["epochs"]),
                (system["footprint_max_bytes"] or 0) / 1e9,
                system["pressure_max"],
            )
            log.info(
                "  %.0f samples/s, idle %.0f %%", last["samples_per_s"], 100 * last["idle_share"]
            )
            write_json(run.run_dir / "metrics.json", metrics)
            run.save()
        metrics["seeds_done"].append(seed)
        longest = max(longest, time.monotonic() - block)
        write_json(run.run_dir / "metrics.json", metrics)


def _rehearse(cfg: Config, run: OpenRun, request: dict[str, Any], metrics: dict[str, Any]) -> None:
    p, total = cfg.pilot, 0.0
    for name in VARIANTS:
        result, system = measure_in_subprocess(
            run.run_dir / "rehearsal" / name,
            request | {"kind": "rehearse", "variant": name},
            WORKER,
            run.run_dir / "code",
        )
        metrics["settings"].append(result | {"system": system})
        total += len(p.seeds) * result["projected_s_per_seed"]
        run.log.info(
            "%s: train %.0f samples/s, val %.0f points/s, %.1f min a seed, footprint %.1f GB, "
            "pressure %s",
            name,
            result["train_samples_per_s"],
            result["val_points_per_s"],
            result["projected_s_per_seed"] / 60,
            (system["footprint_max_bytes"] or 0) / 1e9,
            system["pressure_max"],
        )
    metrics["projected_hours"] = total / 3600
    metrics["max_hours"] = p.max_hours
    run.log.info(
        "projected: %.2f hours for %d seeds (limit %.1f)", total / 3600, len(p.seeds), p.max_hours
    )


def _train(cfg: Config, run: OpenRun, request: dict[str, Any], metrics: dict[str, Any]) -> None:
    started = time.monotonic()
    run.log.info("baselines")
    metrics["baselines"], _ = measure_in_subprocess(
        run.run_dir / "baselines", request | {"kind": "baselines"}, WORKER, run.run_dir / "code"
    )
    settings = {v: request | {"variant": v} for v in VARIANTS}
    seed_by_seed(run, metrics, cfg.pilot.seeds, cfg.pilot.max_hours, settings, started)


def redo_report(cfg: Config, run_id: str) -> Path:
    """The analysis of a finished pilot's stored predictions with this config's `evaluation`."""
    reports = {"pilot": pilot_report, "pilot-horizon": horizon_report}
    run_dir = cfg.run.data_root / "runs" / run_id
    path = run_dir / "manifest.json"
    kind = json.loads(path.read_text()).get("kind") if path.is_file() else None
    if kind not in reports:
        raise RunnerError(f"{run_id} is no pilot run under {cfg.run.data_root}")
    if cfg.evaluation is None or (kind == "pilot-horizon" and cfg.pilot_horizon is None):
        raise RunnerError("hft pilot-report needs the sections the pilot was judged by")
    return reports[kind].analyse(run_dir, cfg)
