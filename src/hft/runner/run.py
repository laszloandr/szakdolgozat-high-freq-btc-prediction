"""Execute an ordered list of stages as one tracked run.

The runner owns everything a stage must not do itself: validation of the pipeline and the
selection, cache keys and reuse, atomic output, seeding, logging and the run record. Layout under
`run.data_root`:

    cache/<stage>/<key>/        a stage's output; it exists only if the stage succeeded
    runs/<run_id>/              config.yaml, manifest.json, run.log (+ metrics.json from stages)
    runs/latest -> <run_id>     moved only by a successful run (requirement O8)
"""

import json
import logging
import os
import secrets
import shutil
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from hft.config import Config, config_hash, dump_config, to_plain
from hft.device import get_device
from hft.runner import provenance
from hft.runner.cache import RunnerError, stage_key, stage_output
from hft.runner.stage import Stage, StageContext
from hft.seed import set_seed

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


@dataclass(frozen=True)
class RunResult:
    run_id: str
    status: str
    run_dir: Path


def execute(
    cfg: Config,
    stages: Sequence[Stage],
    *,
    from_stage: str | None = None,
    to_stage: str | None = None,
    force: bool = False,
    config_path: Path | None = None,
    argv: Sequence[str] | None = None,
) -> RunResult:
    """Run `stages[from_stage..to_stage]`, reusing cached outputs unless `force`.

    Raises RunnerError before creating anything if the pipeline or the selection is invalid.
    A failing stage does not raise: the run is recorded as failed and returned.
    """
    stages = tuple(stages)
    _validate(cfg, stages)
    first, last = _selection(stages, from_stage, to_stage)
    try:
        device = get_device(cfg.run.device)
    except RuntimeError as exc:
        raise RunnerError(str(exc)) from exc

    data_root = cfg.run.data_root
    keys: dict[str, str] = {}
    for stage in stages:
        keys[stage.name] = stage_key(stage, cfg, keys)
    for stage in stages[:first]:
        if not stage_output(data_root, stage.name, keys[stage.name]).is_dir():
            raise RunnerError(
                f"upstream stage {stage.name!r} has no cached output for this configuration; "
                f"run it before starting from {stages[first].name!r}"
            )

    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    runs_root = data_root / "runs"
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(dump_config(cfg))
    log = _open_log(run_dir, run_id)
    record = _new_record(
        cfg, run_id, stages, device, from_stage, to_stage, force, config_path, argv
    )
    _write_json(run_dir / "manifest.json", record)
    started = time.monotonic()
    log.info("run %s started: %d stage(s), data root %s", run_id, len(stages), data_root)

    try:
        failed = False
        for index, stage in enumerate(stages):
            key = keys[stage.name]
            output = stage_output(data_root, stage.name, key)
            entry: dict[str, Any] = {
                "name": stage.name,
                "key": key,
                "output": str(output),
                "status": None,
                "duration_s": None,
                "error": None,
            }
            record["stages"].append(entry)
            if failed:
                entry.update(status="skipped", output=None)
            elif index < first:
                entry["status"] = "reused"
            elif index > last:
                entry.update(status="not_run", output=None)
            elif output.is_dir() and not force:
                entry["status"] = "reused"
                log.info("stage %s: reused %s", stage.name, output)
            else:
                failed = not _run_stage(stage, cfg, keys, output, run_id, device, log, entry)
            _write_json(run_dir / "manifest.json", record)
        record["status"] = "failed" if failed else "succeeded"
    except BaseException:
        record["status"] = "aborted"
        raise
    finally:
        record["ended_at"] = _now()
        record["duration_s"] = round(time.monotonic() - started, 3)
        _write_json(run_dir / "manifest.json", record)
        log.info("run %s %s in %.1f s", run_id, record["status"], record["duration_s"])
        if record["status"] == "succeeded":
            _point_latest(runs_root, run_id)
        _close_log(log)
    return RunResult(run_id=run_id, status=record["status"], run_dir=run_dir)


def _validate(cfg: Config, stages: tuple[Stage, ...]) -> None:
    sections = set(type(cfg).model_fields) - {"run"}
    seen: set[str] = set()
    for stage in stages:
        if stage.name in seen:
            raise RunnerError(f"duplicate stage name {stage.name!r}")
        for name in stage.inputs:
            if name not in seen:
                raise RunnerError(
                    f"stage {stage.name!r} reads {name!r}, which is not an earlier stage"
                )
        for section in stage.config_sections:
            if section == "run":
                raise RunnerError(
                    f"stage {stage.name!r} declares the 'run' section; it is not part of any cache "
                    "key (use seeded=True for the seed)"
                )
            if section not in sections:
                raise RunnerError(
                    f"stage {stage.name!r} declares unknown config section {section!r}"
                )
        seen.add(stage.name)


def _selection(stages: tuple[Stage, ...], start: str | None, stop: str | None) -> tuple[int, int]:
    names = [s.name for s in stages]
    for requested in (start, stop):
        if requested is not None and requested not in names:
            raise RunnerError(f"unknown stage {requested!r}; stages: {', '.join(names) or 'none'}")
    first = names.index(start) if start is not None else 0
    last = names.index(stop) if stop is not None else len(names) - 1
    if start is not None and stop is not None and first > last:
        raise RunnerError(f"--from {start!r} comes after --to {stop!r}")
    return first, last


def _run_stage(
    stage: Stage,
    cfg: Config,
    keys: dict[str, str],
    output: Path,
    run_id: str,
    device: torch.device,
    log: logging.Logger,
    entry: dict[str, Any],
) -> bool:
    """Run one stage into a temp directory and move it into place only on success."""
    data_root = cfg.run.data_root
    tmp = output.parent / f".tmp-{output.name}-{run_id}"
    old = output.parent / f".old-{output.name}-{run_id}"
    stage_log = log.getChild(stage.name)
    started = time.monotonic()
    log.info("stage %s: started", stage.name)
    try:
        tmp.mkdir(parents=True)
        set_seed(cfg.run.seed)
        stage.fn(
            StageContext(
                name=stage.name,
                config=MappingProxyType({s: getattr(cfg, s) for s in stage.config_sections}),
                inputs=MappingProxyType(
                    {n: stage_output(data_root, n, keys[n]) for n in stage.inputs}
                ),
                output_dir=tmp,
                device=device,
                seed=cfg.run.seed,
                log=stage_log,
            )
        )
        _write_json(
            tmp / "_stage.json",
            {
                "stage": stage.name,
                "key": keys[stage.name],
                "run_id": run_id,
                "config": {s: to_plain(getattr(cfg, s)) for s in stage.config_sections},
                "inputs": {n: keys[n] for n in stage.inputs},
            },
        )
        if output.exists():
            output.rename(old)
        tmp.rename(output)
        entry["status"] = "succeeded"
        log.info("stage %s: succeeded", stage.name)
        return True
    except Exception as exc:
        entry.update(
            status="failed",
            output=None,
            error={
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc()[-4000:],
            },
        )
        log.exception("stage %s: failed", stage.name)
        return False
    finally:
        entry["duration_s"] = round(time.monotonic() - started, 3)
        for leftover in (tmp, old):
            if leftover.exists():
                shutil.rmtree(leftover)


def _new_record(
    cfg: Config,
    run_id: str,
    stages: tuple[Stage, ...],
    device: torch.device,
    from_stage: str | None,
    to_stage: str | None,
    force: bool,
    config_path: Path | None,
    argv: Sequence[str] | None,
) -> dict[str, Any]:
    sha, dirty = provenance.git_state(provenance.PROJECT_ROOT)
    env = provenance.environment(device)
    reasons, gaps = [], []
    if sha is None:
        reasons.append("code version unknown")
        gaps.append("code version unknown: not a git checkout or git unavailable")
    if dirty:
        reasons.append("uncommitted changes in the working tree")
        gaps.append("uncommitted changes in the working tree")
    if cfg.run.provisional:
        reasons.append("configuration marked provisional")
    if env["uv_lock_sha256"] is None:
        gaps.append("no uv.lock: dependency versions are not pinned")
    if device.type == "mps":
        gaps.append("MPS results are reproducible only within a tolerance on the same machine")
    return {
        "run_id": run_id,
        "status": "running",
        "started_at": _now(),
        "ended_at": None,
        "duration_s": None,
        "command": list(argv) if argv is not None else None,
        "config_path": str(config_path) if config_path is not None else None,
        "config_hash": config_hash(to_plain(cfg)),
        "pipeline": [s.name for s in stages],
        "selection": {"from": from_stage, "to": to_stage, "force": force},
        "provisional": {"flag": bool(reasons), "reasons": reasons},
        "code": {"git_sha": sha, "dirty": dirty},
        "environment": env,
        "seed": cfg.run.seed,
        "inputs": [],
        "stages": [],
        "reproducibility_gaps": gaps,
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _point_latest(runs_root: Path, run_id: str) -> None:
    tmp = runs_root / f".latest-{run_id}"
    tmp.symlink_to(run_id)
    os.replace(tmp, runs_root / "latest")


def _open_log(run_dir: Path, run_id: str) -> logging.Logger:
    log = logging.getLogger(f"hft.run.{run_id}")
    log.setLevel(logging.INFO)
    log.propagate = False
    formatter = logging.Formatter(_LOG_FORMAT)
    for handler in (logging.FileHandler(run_dir / "run.log"), logging.StreamHandler(sys.stderr)):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    return log


def _close_log(log: logging.Logger) -> None:
    for handler in list(log.handlers):
        handler.close()
        log.removeHandler(handler)
