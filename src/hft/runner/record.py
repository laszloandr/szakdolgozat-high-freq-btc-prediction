"""Run identity, run directory, log and run record, shared by `hft run` and `hft ingest`.

Layout under `run.data_root`:

    runs/<run_id>/              config.yaml, manifest.json, run.log
    runs/latest -> <run_id>     moved only by a successful run (requirement O8)
"""

import json
import logging
import os
import secrets
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from hft.config import Config, config_hash, dump_config, to_plain
from hft.runner import provenance

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


@dataclass
class OpenRun:
    """A run that has started: its directory, its log and its (mutable) record."""

    run_id: str
    run_dir: Path
    record: dict[str, Any]
    log: logging.Logger

    def save(self) -> None:
        write_json(self.run_dir / "manifest.json", self.record)


def start_run(
    cfg: Config,
    *,
    kind: str,
    pipeline: Sequence[str],
    device: torch.device | None,
    config_path: Path | None,
    argv: Sequence[str] | None,
    extra: dict[str, Any] | None = None,
) -> OpenRun:
    """Create `runs/<run_id>/` with the effective config, an open log and the initial record."""
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    run_dir = cfg.run.data_root / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(dump_config(cfg))
    log = _open_log(run_dir, run_id)
    record = _new_record(cfg, run_id, kind, pipeline, device, config_path, argv)
    record.update(extra or {})
    run = OpenRun(run_id=run_id, run_dir=run_dir, record=record, log=log)
    run.save()
    return run


def finish_run(run: OpenRun, status: str, duration_s: float) -> None:
    """Record the final status, move `runs/latest` on success and close the log."""
    run.record["status"] = status
    run.record["ended_at"] = now()
    run.record["duration_s"] = round(duration_s, 3)
    run.save()
    run.log.info("run %s %s in %.1f s", run.run_id, status, duration_s)
    if status == "succeeded":
        _point_latest(run.run_dir.parent, run.run_id)
    _close_log(run.log)


def _new_record(
    cfg: Config,
    run_id: str,
    kind: str,
    pipeline: Sequence[str],
    device: torch.device | None,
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
    if device is not None and device.type == "mps":
        gaps.append("MPS results are reproducible only within a tolerance on the same machine")
    return {
        "run_id": run_id,
        "kind": kind,
        "status": "running",
        "started_at": now(),
        "ended_at": None,
        "duration_s": None,
        "command": list(argv) if argv is not None else None,
        "config_path": str(config_path) if config_path is not None else None,
        "config_hash": config_hash(to_plain(cfg)),
        "pipeline": list(pipeline),
        "provisional": {"flag": bool(reasons), "reasons": reasons},
        "code": {"git_sha": sha, "dirty": dirty},
        "environment": env,
        "seed": cfg.run.seed,
        "inputs": [],
        "reproducibility_gaps": gaps,
    }


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_json(path: Path, data: Any) -> None:
    """Write JSON atomically: a reader sees the old file or the new one, never half of one."""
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
