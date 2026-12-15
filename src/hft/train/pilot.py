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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hft.config import Config, to_plain
from hft.datasets.bench import WARMUP_READ, cache_dirs, hardware
from hft.datasets.chunk_bench import measure_in_subprocess
from hft.device import get_device
from hft.eval import pilot_report
from hft.runner import RunnerError, RunResult
from hft.runner.record import OpenRun, finish_run, start_run, write_json
from hft.sections.pilot import VARIANTS

WORKER = "hft.train.pilot_worker"
PACKAGE = Path(__file__).parents[1]


def run_pilot(
    cfg: Config,
    *,
    rehearse: bool = False,
    config_path: Path | None = None,
    argv: Sequence[str] | None = None,
) -> RunResult:
    p = cfg.pilot
    if p is None or cfg.evaluation is None or cfg.dataset is None:
        raise RunnerError("hft pilot-window needs the dataset, pilot and evaluation sections")
    dirs = cache_dirs(cfg)
    run = start_run(
        cfg,
        kind="pilot-rehearsal" if rehearse else "pilot",
        pipeline=[],
        device=get_device(p.device),
        config_path=config_path,
        argv=argv,
        extra={
            "partitions_read": {
                "train": "cache values and labels: the training samples",
                "warmup": WARMUP_READ,
                "val": "cache values and labels: a few predictions, for their speed"
                if rehearse
                else "cache values and labels: predictions, their scores, and the cut-offs of "
                "imbalance_l1",
                "embargo": "per-day statistics only: the causal z-score of the first val days",
            },
        },
    )
    run.record["inputs"] = [{"stage": n, "key": d.name} for n, d in dirs.items()]
    shutil.copytree(
        PACKAGE, run.run_dir / "code" / "hft", ignore=shutil.ignore_patterns("__pycache__")
    )
    started, status = time.monotonic(), "aborted"
    request = {
        "config": to_plain(cfg),
        "feature_dir": str(dirs["features"]),
        "label_dir": str(dirs["labels"]),
    }
    metrics: dict[str, Any] = {
        "kind": run.record["kind"],
        "status": "running",
        "hardware": hardware(cfg.run.data_root),
        "settings": [],
    }
    try:
        if rehearse:
            _rehearse(cfg, run, request, metrics)
        else:
            _train(cfg, run, request, metrics, started)
            out = pilot_report.analyse(run.run_dir, cfg)
            run.log.info("report: %s", out / "report.md")
        status = "succeeded"
    except Exception as exc:
        status = "failed"
        run.record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        run.log.exception("pilot failed")
    finally:
        write_json(run.run_dir / "metrics.json", metrics | {"status": status})
        finish_run(run, status, time.monotonic() - started)
    return RunResult(run_id=run.run_id, status=status, run_dir=run.run_dir)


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


def _train(
    cfg: Config,
    run: OpenRun,
    request: dict[str, Any],
    metrics: dict[str, Any],
    started: float,
) -> None:
    p, log = cfg.pilot, run.log
    metrics["settings_expected"] = len(p.seeds) * len(VARIANTS)
    metrics["seeds_done"] = []
    log.info("baselines")
    metrics["baselines"], _ = measure_in_subprocess(
        run.run_dir / "baselines", request | {"kind": "baselines"}, WORKER, run.run_dir / "code"
    )
    longest = 0.0
    for seed in p.seeds:
        block = time.monotonic()
        if metrics["seeds_done"] and block - started + longest > 3600 * p.max_hours:
            metrics["stopped_early"] = f"seed {seed} would not fit into {p.max_hours} hours"
            log.warning("%s", metrics["stopped_early"])
            break
        for name in VARIANTS:
            log.info("seed %d, variant %s", seed, name)
            result, system = measure_in_subprocess(
                run.run_dir / "settings" / f"{seed}-{name}",
                request | {"kind": "train", "variant": name, "seed": seed},
                WORKER,
                run.run_dir / "code",
            )
            metrics["settings"].append(result | {"system": system})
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


def redo_report(cfg: Config, run_id: str) -> Path:
    """The analysis of a finished pilot's stored predictions with this config's `evaluation`."""
    if cfg.evaluation is None:
        raise RunnerError("hft pilot-report needs the evaluation section")
    run_dir = cfg.run.data_root / "runs" / run_id
    path = run_dir / "manifest.json"
    if not path.is_file() or json.loads(path.read_text()).get("kind") != "pilot":
        raise RunnerError(f"{run_id} is no pilot run under {cfg.run.data_root}")
    return pilot_report.analyse(run_dir, cfg)
