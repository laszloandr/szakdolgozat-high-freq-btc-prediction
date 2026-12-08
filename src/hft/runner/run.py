"""Execute an ordered list of stages as one tracked run.

The runner owns everything a stage must not do itself: validation of the pipeline and the
selection, cache keys and reuse, atomic output, seeding, logging and the run record. Layout under
`run.data_root`:

    cache/<stage>/<key>/        a stage's output; it exists only if the stage succeeded
    runs/<run_id>/              the run record (hft.runner.record)
"""

import logging
import shutil
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from hft.config import Config, to_plain
from hft.device import get_device
from hft.runner.cache import RunnerError, data_identity, stage_key, stage_output
from hft.runner.record import finish_run, start_run, write_json
from hft.runner.stage import Stage, StageContext
from hft.seed import set_seed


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
    data = {s.name: data_identity(s, cfg) for s in stages if s.data_key is not None}
    for stage in stages[:first]:
        if not stage_output(data_root, stage.name, keys[stage.name]).is_dir():
            raise RunnerError(
                f"upstream stage {stage.name!r} has no cached output for this configuration; "
                f"run it before starting from {stages[first].name!r}"
            )

    run = start_run(
        cfg,
        kind="pipeline",
        pipeline=[s.name for s in stages],
        device=device,
        config_path=config_path,
        argv=argv,
        extra={"selection": {"from": from_stage, "to": to_stage, "force": force}, "stages": []},
    )
    record, log = run.record, run.log
    record["inputs"] = [{"stage": name, "data": ident} for name, ident in data.items()]
    started = time.monotonic()
    log.info("run %s started: %d stage(s), data root %s", run.run_id, len(stages), data_root)

    status = "aborted"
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
                failed = not _run_stage(
                    stage, cfg, keys, output, run.run_id, device, log, entry, data.get(stage.name)
                )
            run.save()
        status = "failed" if failed else "succeeded"
    finally:
        finish_run(run, status, time.monotonic() - started)
    return RunResult(run_id=run.run_id, status=status, run_dir=run.run_dir)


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
            if getattr(cfg, section) is None:
                raise RunnerError(
                    f"stage {stage.name!r} needs config section {section!r}, which is not set"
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
    data: Any = None,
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
                data_root=data_root,
                device=device,
                seed=cfg.run.seed,
                log=stage_log,
            )
        )
        write_json(
            tmp / "_stage.json",
            {
                "stage": stage.name,
                "key": keys[stage.name],
                "run_id": run_id,
                "config": {s: to_plain(getattr(cfg, s)) for s in stage.config_sections},
                "inputs": {n: keys[n] for n in stage.inputs},
                "data": data,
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
