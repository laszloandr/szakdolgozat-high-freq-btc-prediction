"""`hft pilot-horizon`: how far ahead the book tells the direction (ADR 0007).

A tracked run of kind `pilot-horizon`. First the labels of every horizon, through the pipeline's own
`labels` stage (a cache hit when they exist). Then the simple signals of every horizon, and seed by
seed one DeepLOB per horizon, trained exactly like the window pilot's: only the labels differ.

Written to the run directory: `signals/<horizon>/`, `settings/<seed>-<horizon>/` (as the window
pilot's settings), `metrics.json`, `code/` and `analysis/` (`hft.eval.horizon_report`).

`--rehearse` times the first horizon and projects the run; every horizon costs the same.
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hft import pipeline
from hft.config import Config, to_plain
from hft.datasets.bench import cache_dirs
from hft.datasets.chunk_bench import measure_in_subprocess
from hft.eval import horizon_report
from hft.runner import RunnerError, RunResult, execute
from hft.runner.record import OpenRun, write_json
from hft.train.pilot import WORKER, partitions_read, seed_by_seed, tracked

SIGNALS = "hft.train.horizon_worker"


def horizon_configs(cfg: Config) -> dict[str, Config]:
    """The configuration of every horizon: this one with its own `labels`."""
    plain = to_plain(cfg)
    return {
        h.name: Config.model_validate(plain | {"labels": to_plain(h)})
        for h in cfg.pilot_horizon.horizons
    }


def _labels(cfg: Config, config_path: Path | None, argv: Sequence[str] | None) -> dict[str, Path]:
    result = execute(
        cfg,
        pipeline.STAGES,
        from_stage="labels",
        to_stage="labels",
        config_path=config_path,
        argv=argv,
    )
    if result.status != "succeeded":
        raise RunnerError(f"the labels run {result.run_id} failed: {result.run_dir}")
    return cache_dirs(cfg)


def run_horizon_pilot(
    cfg: Config,
    *,
    rehearse: bool = False,
    config_path: Path | None = None,
    argv: Sequence[str] | None = None,
) -> RunResult:
    p, ph = cfg.pilot, cfg.pilot_horizon
    if ph is None or p is None or cfg.evaluation is None or cfg.dataset is None:
        raise RunnerError(
            "hft pilot-horizon needs the dataset, pilot, pilot_horizon and evaluation sections"
        )
    configs = horizon_configs(cfg)
    if rehearse:
        configs = dict(list(configs.items())[:1])
    requests, inputs = {}, []
    for name, c in configs.items():
        dirs = _labels(c, config_path, argv)
        inputs += [{"stage": n, "key": d.name, "horizon": name} for n, d in dirs.items()]
        requests[name] = {
            "config": to_plain(c),
            "feature_dir": str(dirs["features"]),
            "label_dir": str(dirs["labels"]),
            "variant": ph.variant,
        }

    def body(run: OpenRun, metrics: dict[str, Any]) -> None:
        started = time.monotonic()
        metrics["signals"] = {}
        for name, request in requests.items():
            run.log.info("simple signals, %s", name)
            got, system = measure_in_subprocess(
                run.run_dir / "signals" / name, request, SIGNALS, run.run_dir / "code"
            )
            metrics["signals"][name] = got | {"system": system}
            run.log.info(
                "  %.0f s, logistic regression on %d samples in %d steps",
                got["elapsed_s"],
                got["logistic"]["samples"],
                got["logistic"]["iterations"],
            )
            write_json(run.run_dir / "metrics.json", metrics)
        if rehearse:
            _project(cfg, run, next(iter(requests.values())), metrics)
            return
        seed_by_seed(run, metrics, p.seeds, ph.max_hours, requests, started)
        out = horizon_report.analyse(run.run_dir, cfg)
        run.log.info("report: %s", out / "report.md")

    partitions = partitions_read(rehearse)
    if not rehearse:
        partitions["val"] = "cache values and labels: predictions, the simple signals, their scores"
    return tracked(
        cfg,
        "pilot-horizon-rehearsal" if rehearse else "pilot-horizon",
        body,
        inputs=inputs,
        partitions=partitions,
        config_path=config_path,
        argv=argv,
    )


def _project(cfg: Config, run: OpenRun, request: dict[str, Any], metrics: dict[str, Any]) -> None:
    ph, n = cfg.pilot_horizon, len(cfg.pilot_horizon.horizons)
    result, system = measure_in_subprocess(
        run.run_dir / "rehearsal", request | {"kind": "rehearse"}, WORKER, run.run_dir / "code"
    )
    metrics["settings"].append(result | {"system": system})
    (simple,) = metrics["signals"].values()
    total = n * (simple["elapsed_s"] + len(cfg.pilot.seeds) * result["projected_s_per_seed"])
    metrics |= {"projected_hours": total / 3600, "max_hours": ph.max_hours}
    run.log.info(
        "projected: %.2f hours for %d horizons and %d seeds, without the label caches (limit %.1f)",
        total / 3600,
        n,
        len(cfg.pilot.seeds),
        ph.max_hours,
    )
