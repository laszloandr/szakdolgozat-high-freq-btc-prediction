"""`hft bench-threads`: batch preparation on several threads (ADR 0005 A9, decision 32).

A tracked run of kind `bench`. For every repetition × input × setting of the `bench_threads`
section (the inline reference, then each thread count), one setting runs in a process of its own
(`thread_bench_worker`) while this process samples the system every 0.25 s, as `hft bench-chunks`
does. The settings of one repetition and input run back to back, in an order rotated per
repetition, so slow drift (heat, background work) does not favour one of them.

Written to the run directory:
- `settings/NNN/request.json`, `result.json`, `monitor.json`: each setting's input, the worker's
  result and the system samples;
- `metrics.json`: the run's status and how many settings it expects; per setting samples/s, the
  estimated training epoch of the data path, batch latency, the consumer's wait (all batches,
  within chunks, at chunk switches) and starvation, CPU time and cores used, memory, disk reads;
  the speed-up against 1 thread and the efficiency (speed-up / threads) of the same repetition and
  input; the hardware;

Throughput, speed-up and efficiency are the scaling signal. Starvation is not, here: the consumer
takes each batch at once, so it finds batches unready even when the threads scale perfectly
(validity review of A9, W1). It becomes meaningful in the phase-6 timing, where the model step is
the consumer.
- `manifest.json`: the run record with the cache keys it read.

Reads train days only. Nothing is written to disk but JSON.
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hft.config import BenchInput, Config, DatasetConfig, to_plain
from hft.datasets import probes
from hft.datasets.bench import WARMUP_READ, cache_dirs, hardware, input_name
from hft.datasets.chunk_bench import measure_in_subprocess, system_state
from hft.runner import RunnerError, RunResult
from hft.runner.record import finish_run, start_run, write_json

WORKER = "hft.datasets.thread_bench_worker"


def setting_order(threads: Sequence[int], *, inline: bool, rep: int) -> list[int]:
    """The thread counts of one repetition (0 = the inline reference), rotated by `rep`."""
    items = ([0] if inline else []) + list(threads)
    k = rep % len(items)
    return items[k:] + items[:k]


def label(threads: int) -> str:
    return "inline" if threads == 0 else f"{threads} threads"


def run_thread_bench(
    cfg: Config, *, config_path: Path | None = None, argv: Sequence[str] | None = None
) -> RunResult:
    b, base = cfg.bench_threads, cfg.dataset
    if b is None or base is None:
        raise RunnerError("hft bench-threads needs the dataset and bench_threads sections")
    dirs = cache_dirs(cfg)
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
            for inp in b.inputs:
                spec = DatasetConfig.model_validate(
                    base.model_dump() | inp.model_dump() | {"window": b.window}
                )
                for threads in setting_order(b.threads, inline=b.inline_reference, rep=rep):
                    n += 1
                    log.info("setting %d: rep %d %s %s", n, rep, input_name(inp), label(threads))
                    request = {
                        "config": to_plain(cfg),
                        "spec": to_plain(spec),
                        "feature_dir": str(dirs["features"]),
                        "label_dir": str(dirs["labels"]),
                        "threads": threads,
                        "rep": rep,
                        "chunks": b.chunks,
                        "batch_size": b.batch_size,
                        "queue_depth": b.queue_depth,
                    }
                    result, system = measure_in_subprocess(
                        run.run_dir / "settings" / f"{n:03d}", request, module=WORKER
                    )
                    run.record["floor_bound"][input_name(inp)] = result.pop("floor_bound")
                    settings.append(_head(n, inp, threads) | result | {"system": system})
                    log.info(
                        "  %.0f samples/s, epoch %.0f s, %.2f cores, batch p99 %.1f ms, "
                        "footprint %.2f GB, pressure %s",
                        result["samples_per_s"],
                        result["est_train_epoch_s"],
                        result["cpu"]["cores_used"],
                        1000 * result["latency_s"]["p99"],
                        result["rusage"].get("lifetime_max_phys_footprint_bytes", 0) / 1e9,
                        system["pressure_max"],
                    )
                    write_json(
                        run.run_dir / "metrics.json",
                        _metrics(cfg, settings, system_start, "running"),
                    )
                    run.save()
        status = "succeeded"
    except Exception as exc:
        status = "failed"
        run.record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        log.exception("bench-threads failed")
    finally:
        # an aborted or failed run must not leave a metrics file that looks complete
        write_json(run.run_dir / "metrics.json", _metrics(cfg, settings, system_start, status))
        finish_run(run, status, time.monotonic() - started)
    return RunResult(run_id=run.run_id, status=status, run_dir=run.run_dir)


def _head(n: int, inp: BenchInput, threads: int) -> dict[str, Any]:
    return {
        "run_order": n,
        "input": input_name(inp),
        "price": inp.price,
        "volume": inp.volume,
        "aux": list(inp.aux),
        "label": label(threads),
    }


def scaling(settings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each setting with its speed-up against 1 thread of the same repetition and input, and its
    efficiency (speed-up / threads; none for the inline reference). Missing until that 1-thread
    setting has run."""
    one = {(s["rep"], s["input"]): s["samples_per_s"] for s in settings if s["threads"] == 1}
    out = []
    for s in settings:
        base = one.get((s["rep"], s["input"]))
        speedup = s["samples_per_s"] / base if base else None
        efficiency = speedup / s["threads"] if speedup is not None and s["threads"] else None
        out.append(s | {"speedup_vs_1_thread": speedup, "efficiency": efficiency})
    return out


def _metrics(
    cfg: Config, settings: list[dict[str, Any]], system_start: dict, status: str
) -> dict[str, Any]:
    b = cfg.bench_threads
    per_rep = len(b.inputs) * (len(b.threads) + int(b.inline_reference))
    return {
        "kind": "bench_threads",
        "status": status,  # running, succeeded, failed or aborted, as in the run record
        "settings_expected": b.repetitions * per_rep,
        "settings_done": len(settings),
        "data_path_only": True,  # no model compute; the phase-6 timing adds it (ADR 0005 A9)
        "split": b.split,
        "train_chunk_days": cfg.dataset.train_chunk_days,
        "queue_depth": b.queue_depth,
        "starvation": "a batch is starved when it is not ready as the consumer asks for it; here "
        "the consumer takes every batch at once, so batches are often unready even when the "
        "threads scale perfectly: not a scaling signal (use samples_per_s, speedup_vs_1_thread, "
        "efficiency); a chunk's first batch also waits for the chunk's load",
        "scaling_signal": ["samples_per_s", "speedup_vs_1_thread", "efficiency"],
        "page_cache": "every file of a setting's days is evicted before its clock starts "
        "(msync MS_INVALIDATE; page_cache.resident_after_evict records the result); chunks are "
        "read with F_NOCACHE, so their explicit copy is the only one",
        "pressure_levels": {str(k): v for k, v in probes.PRESSURE_LEVELS.items()},
        "system_at_start": system_start,
        "hardware": hardware(cfg.run.data_root),
        "settings": scaling(settings),
    }
