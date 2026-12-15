"""`hft bench-data`: the data-path throughput of the windowed dataset (phase 5; ADR 0005 A6).

A tracked run of kind `bench`. Every combination in the `bench_data` section (input × window ×
batch size × order) is measured in a process of its own (`hft.datasets.bench_worker`) over the
same training decision points (training stride, epoch-0 offset), sequentially or shuffled, so the
two orders differ only in access order. Written to the run directory:

- `settings/NN/request.json`, `result.json`: each setting's input and raw result;

- `metrics.json`: per setting samples/s, MB/s, batch latency (p50, p95, p99), peak memory, index
  time, and the estimated duration of one training epoch and one validation pass of the data path
  alone (no model compute; that is the phase-6 timing); the hardware;
- `manifest.json`: the run record with the feature and label cache keys it read, and the days on
  which a σ floor binds per input.

Reads only train days for the measurement and counts the val decision points (no values) for the
estimate; never the test split.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hft import pipeline
from hft.config import BenchInput, Config, DatasetConfig, to_plain
from hft.datasets.splits import Split
from hft.datasets.windows import WindowDataset
from hft.runner import RunnerError, RunResult
from hft.runner.cache import stage_key, stage_output
from hft.runner.record import finish_run, start_run, write_json

# The first train days are z-scored with the statistics of the warm-up days before them (D1);
# causal statistics, not samples, but a partition the run reads (data-separation.md).
WARMUP_READ = "per-day statistics only: the causal z-score of the first train days (D-5 … D-1)"


def cache_dirs(cfg: Config) -> dict[str, Path]:
    """The feature and label cache directories of this configuration (the pipeline's keys)."""
    keys: dict[str, str] = {}
    for stage in pipeline.STAGES:
        keys[stage.name] = stage_key(stage, cfg, keys)
    dirs = {n: stage_output(cfg.run.data_root, n, keys[n]) for n in ("features", "labels")}
    for name, path in dirs.items():
        if not path.is_dir():
            raise RunnerError(f"no {name} cache for this configuration at {path}; run `hft run`")
    return dirs


def input_name(i: BenchInput) -> str:
    return f"{i.price}/{i.volume}/{'+'.join(i.aux) or 'none'}"


def _sysctl(name: str) -> str | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True)
    except OSError, subprocess.CalledProcessError:
        return None
    return out.stdout.strip() or None


def hardware(data_root: Path) -> dict[str, Any]:
    def as_int(value: str | None) -> int | None:
        return int(value) if value is not None and value.isdigit() else None

    disk = shutil.disk_usage(data_root)
    memory = as_int(_sysctl("hw.memsize"))
    if memory is None and hasattr(os, "sysconf"):
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "cpu": _sysctl("machdep.cpu.brand_string") or platform.processor() or None,
        "cores_logical": os.cpu_count(),
        "cores_physical": as_int(_sysctl("hw.physicalcpu")),
        "cores_performance": as_int(_sysctl("hw.perflevel0.physicalcpu")),
        "cores_efficiency": as_int(_sysctl("hw.perflevel1.physicalcpu")),
        "memory_bytes": memory,
        "os": platform.platform(),
        "macos": platform.mac_ver()[0] or None,
        "data_root_disk_total_bytes": disk.total,
        "data_root_disk_free_bytes": disk.free,
    }


def run_bench(
    cfg: Config, *, config_path: Path | None = None, argv: Sequence[str] | None = None
) -> RunResult:
    b, base = cfg.bench_data, cfg.dataset
    if b is None or base is None:
        raise RunnerError("hft bench-data needs the dataset and bench_data sections")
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
            # data-separation.md: what each partition contributed
            "partitions_read": {
                "train": "cache values and labels: the measurement",
                "warmup": WARMUP_READ,
                "val": "block ids and label existence only: the number of val decision points "
                "for the val-pass estimate; val statistics are loaded and checked by the dataset, "
                "but no value, class or statistic is used or recorded",
            },
        },
    )
    run.record["inputs"] = [{"stage": n, "key": p.name} for n, p in dirs.items()]
    log, started, status = run.log, time.monotonic(), "aborted"
    settings: list[dict[str, Any]] = []
    try:
        val_points = {
            w: len(
                WindowDataset(
                    cfg,
                    Split.VAL,
                    feature_dir=dirs["features"],
                    label_dir=dirs["labels"],
                    spec=base.model_copy(update={"window": w}),
                )
            )
            for w in b.windows
        }
        combos = [
            (i, w, bs, o)
            for i in b.inputs
            for w in b.windows
            for bs in b.batch_sizes
            for o in b.orders
        ]
        starts = dict.fromkeys(b.orders, 0)  # disjoint slices per order (ADR 0005 A6)
        for n, (inp, window, batch_size, order) in enumerate(combos, 1):
            spec = DatasetConfig.model_validate(
                base.model_dump() | inp.model_dump() | {"window": window}
            )
            log.info(
                "setting %d/%d: %s W=%d B=%d %s",
                n,
                len(combos),
                input_name(inp),
                window,
                batch_size,
                order,
            )
            result = _measure_in_subprocess(
                run.run_dir / "settings" / f"{n:02d}",
                {
                    "config": to_plain(cfg),
                    "spec": to_plain(spec),
                    "feature_dir": str(dirs["features"]),
                    "label_dir": str(dirs["labels"]),
                    "batch_size": batch_size,
                    "order": order,
                    "batches": b.batches,
                    "start": starts[order],
                },
            )
            starts[order] += b.batches * batch_size
            run.record["floor_bound"][input_name(inp)] = result.pop("floor_bound")
            sps = result["samples_per_s"]
            settings.append(
                {
                    "run_order": n,
                    "input": input_name(inp),
                    "price": inp.price,
                    "volume": inp.volume,
                    "aux": list(inp.aux),
                    "window": window,
                    "batch_size": batch_size,
                    "order": order,
                    "stride": spec.train_stride,
                    **result,
                    "val_points": val_points[window],
                    "est_train_epoch_s": result["epoch_points"] / sps,
                    "est_val_pass_s": val_points[window] / sps,
                }
            )
            log.info(
                "  %.0f samples/s, p50 %.3f s, p99 %.3f s, peak %.0f MB",
                sps,
                result["latency_s"]["p50"],
                result["latency_s"]["p99"],
                result["rss_bytes"]["peak"] / 1e6,
            )
            write_json(run.run_dir / "metrics.json", _metrics(cfg, settings))
            run.save()
        status = "succeeded"
    except Exception as exc:
        status = "failed"
        run.record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        log.exception("bench failed")
    finally:
        finish_run(run, status, time.monotonic() - started)
    return RunResult(run_id=run.run_id, status=status, run_dir=run.run_dir)


def _measure_in_subprocess(where: Path, request: dict[str, Any]) -> dict[str, Any]:
    """One setting in a fresh interpreter; its request and result stay in the run directory."""
    where.mkdir(parents=True)
    req, out = where / "request.json", where / "result.json"
    write_json(req, request)
    proc = subprocess.run(
        [sys.executable, "-m", "hft.datasets.bench_worker", str(req), str(out)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"bench setting {where.name} failed:\n{proc.stderr[-4000:]}")
    return json.loads(out.read_text())


def _metrics(cfg: Config, settings: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "kind": "bench",
        "data_path_only": True,  # no model compute; estimates exclude the network (phase 6)
        "split": cfg.bench_data.split,
        "batches_per_setting": cfg.bench_data.batches,
        "rss_unit": "bytes",
        "page_cache": "not purged; settings ran in run_order and read disjoint slices of the "
        "epoch-0 points, so no setting re-reads another's samples (rows of nearby samples may "
        "still share pages)",
        "hardware": hardware(cfg.run.data_root),
        "settings": settings,
    }
