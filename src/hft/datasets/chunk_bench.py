"""`hft bench-chunks`: chunked shuffle read by memmap, preload or prefetch (ADR 0005 A7).

A tracked run of kind `bench`. For every repetition × chunk size × input × strategy of the
`bench_chunks` section, one setting runs in a process of its own (`chunk_bench_worker`) while
this process samples the system every 0.25 s: memory pressure level, swap in use, free memory and
the worker's physical footprint. The strategies of one repetition run back to back, in an order
rotated per repetition, so slow drift (heat, background work) does not favour one of them.

A setting whose explicitly held chunk data (preload: the largest chunk; prefetch: the largest two
consecutive chunks) exceeds `memory_budget_gb` is skipped and recorded as skipped. The memmap
strategy holds nothing explicitly; the OS manages its page cache.

Written to the run directory:
- `settings/NN/request.json`, `result.json`, `monitor.json`: each setting's input, the worker's
  result and the system samples;
- `metrics.json`: per setting samples/s, the estimated training epoch, batch latency, per-chunk
  load, wait and consume times, memory (peak RSS, physical footprint, pressure, swap), physical
  disk reads (the worker's and the system's) and system paging deltas; the hardware;
- `manifest.json`: the run record with the cache keys it read.

Reads train days only. Nothing is written to disk but JSON: the preloaded arrays live in the
worker's memory and die with it.
"""

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hft.config import BenchInput, Config, DatasetConfig, to_plain
from hft.datasets import probes
from hft.datasets.bench import WARMUP_READ, cache_dirs, hardware, input_name
from hft.datasets.chunk_bench_worker import chunk_day_plan
from hft.datasets.splits import Split, days
from hft.features.represent import STORED_AUX
from hft.runner import RunnerError, RunResult
from hft.runner.record import finish_run, start_run, write_json

SAMPLE_S = 0.25


def day_bytes(feature_dir: Path, label_dir: Path, day: str, aux: Sequence[str]) -> int:
    """Bytes of the files one day of this input reads (the columns `WindowDataset` opens)."""
    names = ["ts", "block", "price", "size"] + [c for c in aux if c in STORED_AUX]
    paths = [feature_dir / f"date={day}" / f"{c}.npy" for c in names]
    paths.append(label_dir / f"date={day}" / "y.npy")
    return sum(p.stat().st_size for p in paths)


def held_bytes(strategy: str, chunk_bytes: list[int]) -> int:
    """Chunk data a strategy holds in RAM at once: none, the largest chunk, or two in a row."""
    if strategy == "memmap":
        return 0
    if strategy == "preload" or len(chunk_bytes) < 2:
        return max(chunk_bytes)
    return max(a + b for a, b in zip(chunk_bytes, chunk_bytes[1:], strict=False))


def rotated(items: Sequence[str], rep: int) -> list[str]:
    k = rep % len(items)
    return list(items[k:]) + list(items[:k])


def run_chunk_bench(
    cfg: Config, *, config_path: Path | None = None, argv: Sequence[str] | None = None
) -> RunResult:
    b, base = cfg.bench_chunks, cfg.dataset
    if b is None or base is None:
        raise RunnerError("hft bench-chunks needs the dataset and bench_chunks sections")
    dirs = cache_dirs(cfg)
    train = [f"{d:%Y-%m-%d}" for d in days(cfg.splits, Split.TRAIN)]
    budget = round(b.memory_budget_gb * 1e9)
    run = start_run(
        cfg,
        kind="bench",
        pipeline=[],
        device=None,
        config_path=config_path,
        argv=argv,
        extra={
            "floor_bound": {},
            "partitions_read": {
                "train": "cache values and labels: the measurement",
                "warmup": WARMUP_READ,
            },
        },
    )
    run.record["inputs"] = [{"stage": n, "key": p.name} for n, p in dirs.items()]
    log, started, status = run.log, time.monotonic(), "aborted"
    settings: list[dict[str, Any]] = []
    system_start = system_state()
    try:
        n = 0
        for rep in range(b.repetitions):
            for chunk_days in b.chunk_days:
                plan = chunk_day_plan(len(train), cfg.run.seed, rep, chunk_days, b.chunks)
                for inp in b.inputs:
                    spec = DatasetConfig.model_validate(
                        base.model_dump() | inp.model_dump() | {"window": b.window}
                    )
                    chunk_bytes = [
                        sum(
                            day_bytes(dirs["features"], dirs["labels"], train[k], inp.aux)
                            for k in c.tolist()
                        )
                        for c in plan
                    ]
                    for strategy in rotated(b.strategies, rep):
                        n += 1
                        head = _head(n, rep, chunk_days, inp, strategy, b, chunk_bytes)
                        need = held_bytes(strategy, chunk_bytes)
                        if need > budget:
                            log.info(
                                "setting %d: %s C=%d %s skipped (%.1f GB > budget %.1f GB)",
                                n,
                                input_name(inp),
                                chunk_days,
                                strategy,
                                need / 1e9,
                                budget / 1e9,
                            )
                            settings.append(
                                head | {"skipped": "memory budget", "needs_bytes": need}
                            )
                            continue
                        log.info(
                            "setting %d: rep %d %s C=%d %s",
                            n,
                            rep,
                            input_name(inp),
                            chunk_days,
                            strategy,
                        )
                        request = {
                            "config": to_plain(cfg),
                            "spec": to_plain(spec),
                            "feature_dir": str(dirs["features"]),
                            "label_dir": str(dirs["labels"]),
                            "strategy": strategy,
                            "rep": rep,
                            "chunk_days": chunk_days,
                            "chunks": b.chunks,
                            "batch_size": b.batch_size,
                        }
                        result, system = measure_in_subprocess(
                            run.run_dir / "settings" / f"{n:03d}", request
                        )
                        run.record["floor_bound"][input_name(inp)] = result.pop("floor_bound")
                        settings.append(head | {"needs_bytes": need} | result | {"system": system})
                        log.info(
                            "  %.0f samples/s, epoch %.0f s, footprint %.2f GB, pressure %s, "
                            "swap +%.0f MB",
                            result["samples_per_s"],
                            result["est_train_epoch_s"],
                            result["rusage"].get("lifetime_max_phys_footprint_bytes", 0) / 1e9,
                            system["pressure_max"],
                            (system["swap_used_delta_bytes"] or 0) / 1e6,
                        )
                        write_json(
                            run.run_dir / "metrics.json", _metrics(cfg, settings, system_start)
                        )
                        run.save()
        write_json(run.run_dir / "metrics.json", _metrics(cfg, settings, system_start))
        status = "succeeded"
    except Exception as exc:
        status = "failed"
        run.record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        log.exception("bench-chunks failed")
    finally:
        finish_run(run, status, time.monotonic() - started)
    return RunResult(run_id=run.run_id, status=status, run_dir=run.run_dir)


def _head(n, rep, chunk_days, inp: BenchInput, strategy, b, chunk_bytes) -> dict[str, Any]:
    return {
        "run_order": n,
        "rep": rep,
        "chunk_days": chunk_days,
        "input": input_name(inp),
        "price": inp.price,
        "volume": inp.volume,
        "aux": list(inp.aux),
        "strategy": strategy,
        "window": b.window,
        "batch_size": b.batch_size,
        "chunk_bytes": chunk_bytes,
    }


def system_state() -> dict[str, Any]:
    return {
        "pressure_level": probes.pressure_level(),
        "swap_used_bytes": probes.swap_used(),
        "free_bytes": probes.free_bytes(),
        "vm": probes.vm_counters(),
        "disk_bytes_read": probes.disk_bytes_read(),
    }


def measure_in_subprocess(
    where: Path,
    request: dict[str, Any],
    module: str = "hft.datasets.chunk_bench_worker",
    code: Path | None = None,
) -> tuple[dict, dict]:
    """One setting in a fresh interpreter (`python -m module request result`), sampled from here
    while it runs. `code`: a directory whose `hft` package is imported instead of the installed
    one."""
    where.mkdir(parents=True)
    req, out, log_path = where / "request.json", where / "result.json", where / "worker.log"
    write_json(req, request)
    before = system_state()
    samples = []
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", module, str(req), str(out)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ | ({"PYTHONPATH": str(code)} if code else {}),
        )
        t0 = time.monotonic()
        while True:
            usage = probes.proc_rusage(proc.pid)
            samples.append(
                {
                    "t": round(time.monotonic() - t0, 3),
                    "pressure": probes.pressure_level(),
                    "swap_used": probes.swap_used(),
                    "free": probes.free_bytes(),
                    "footprint": usage["phys_footprint"] if usage else None,
                    "resident": usage["resident_size"] if usage else None,
                }
            )
            try:
                proc.wait(timeout=SAMPLE_S)
                break
            except subprocess.TimeoutExpired:
                continue
    after = system_state()
    if proc.returncode != 0:
        raise RuntimeError(f"setting {where.name} failed:\n{log_path.read_text()[-4000:]}")
    log_path.unlink()  # empty on success; kept only when a setting fails
    write_json(where / "monitor.json", {"sample_s": SAMPLE_S, "samples": samples})
    return json.loads(out.read_text()), system_summary(before, after, samples)


def system_summary(before: dict, after: dict, samples: list[dict]) -> dict[str, Any]:
    def known(key: str) -> list[int]:
        return [s[key] for s in samples if s[key] is not None]

    pressure, swap, free = known("pressure"), known("swap_used"), known("free")
    swap_delta = (
        after["swap_used_bytes"] - before["swap_used_bytes"]
        if after["swap_used_bytes"] is not None and before["swap_used_bytes"] is not None
        else None
    )
    disk = (
        after["disk_bytes_read"] - before["disk_bytes_read"]
        if after["disk_bytes_read"] is not None and before["disk_bytes_read"] is not None
        else None
    )
    return {
        "pressure_start": before["pressure_level"],
        "pressure_max": max(pressure) if pressure else None,
        "pressure_s_above_normal": SAMPLE_S * sum(p > 1 for p in pressure),
        "swap_used_start_bytes": before["swap_used_bytes"],
        "swap_used_max_bytes": max(swap) if swap else None,
        "swap_used_delta_bytes": swap_delta,
        "free_min_bytes": min(free) if free else None,
        "footprint_max_bytes": max(known("footprint"), default=None),
        "resident_max_bytes": max(known("resident"), default=None),
        "vm_delta_pages": {k: after["vm"][k] - before["vm"].get(k, 0) for k in after["vm"]},
        "system_disk_bytes_read": disk,
    }


def _metrics(cfg: Config, settings: list[dict[str, Any]], system_start: dict) -> dict[str, Any]:
    b = cfg.bench_chunks
    return {
        "kind": "bench_chunks",
        "data_path_only": True,  # no model compute; estimates exclude the network (phase 6)
        "split": b.split,
        "memory_budget_bytes": round(b.memory_budget_gb * 1e9),
        "rss_unit": "bytes",
        "page_cache": "every file of a setting's days is evicted before its clock starts "
        "(msync MS_INVALIDATE; page_cache.resident_after_evict records the result); preload and "
        "prefetch read with F_NOCACHE, so their explicit copy is the only one",
        "pressure_levels": {str(k): v for k, v in probes.PRESSURE_LEVELS.items()},
        "system_at_start": system_start,
        "hardware": hardware(cfg.run.data_root),
        "settings": settings,
    }
