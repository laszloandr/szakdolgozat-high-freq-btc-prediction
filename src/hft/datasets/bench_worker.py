"""One setting of the data-path measurement, run in a process of its own (ADR 0005 A6).

Run as `python -m hft.datasets.bench_worker <request.json> <result.json>`. Kept free of torch and
of the runner, so that a setting's peak memory is the dataset's and not the libraries' of the
parent process (a multiprocessing child would re-import the parent's `__main__`, the `hft` CLI, and
with it torch). `ru_maxrss` only grows within a process, which is why each setting gets a fresh one.
"""

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from hft.config import Config, DatasetConfig
from hft.datasets.splits import Split
from hft.datasets.windows import WindowDataset
from hft.features.represent import STORED_AUX


def rss_to_bytes(maxrss: int, platform: str) -> int:
    """`ru_maxrss` in bytes: macOS reports bytes, Linux and the BSDs kilobytes."""
    return int(maxrss) if platform == "darwin" else int(maxrss) * 1024


def peak_rss_bytes() -> int:
    return rss_to_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform)


def row_bytes(depth: int, aux: tuple[str, ...]) -> int:
    """Bytes of the cache read per grid row: block, prices, sizes and the stored aux columns."""
    return 4 + 2 * depth * 4 * 2 + 4 * sum(c in STORED_AUX for c in aux)


def measure(
    cfg: Config,
    spec: DatasetConfig,
    feature_dir: Path,
    label_dir: Path,
    batch_size: int,
    order: str,
    batches: int,
    start: int = 0,
) -> dict[str, Any]:
    """Build the train dataset, then time `batches` reads of the epoch-0 training points, from
    position `start` of the sequential or shuffled list (wrapping at its end).

    Settings of one bench run get disjoint slices, so a later setting does not read rows that an
    earlier one left in the page cache."""
    baseline = peak_rss_bytes()
    started = time.perf_counter()
    ds = WindowDataset(cfg, Split.TRAIN, feature_dir=feature_dir, label_dir=label_dir, spec=spec)
    index_s = time.perf_counter() - started
    after_index = peak_rss_bytes()
    d, r = ds.train_points(epoch=0, shuffle=order == "shuffled")
    if len(r) == 0:
        raise ValueError(f"no training decision point with window {spec.window}")
    epoch_points = len(r)
    take = (start + np.arange(batches * batch_size)) % epoch_points
    d, r = d[take], r[take]
    latencies, samples, out_bytes, days_read = [], 0, 0, set()
    for i in range(batches):
        lo = i * batch_size
        if lo >= len(r):
            break
        t = time.perf_counter()
        batch = ds.read(d[lo : lo + batch_size], r[lo : lo + batch_size])
        latencies.append(time.perf_counter() - t)
        samples += len(batch.y)
        out_bytes += batch.level.nbytes + batch.aux.nbytes
        days_read |= set(np.unique(batch.day).tolist())
    lat = np.array(latencies)
    total = float(lat.sum())
    read_bytes = samples * (spec.window + 1) * row_bytes(ds.depth, spec.aux)
    return {
        "batches": len(latencies),
        "samples": samples,
        "days_read": len(days_read),
        "index_s": round(index_s, 3),
        "epoch_points": int(epoch_points),
        "start": start,
        "wrapped": start + batches * batch_size > epoch_points,
        "samples_per_s": samples / total,
        "cache_mb_per_s": read_bytes / total / 1e6,
        "output_mb_per_s": out_bytes / total / 1e6,
        "latency_s": {
            "first": float(lat[0]),
            "p50": float(np.quantile(lat, 0.50)),
            "p95": float(np.quantile(lat, 0.95)),
            "p99": float(np.quantile(lat, 0.99)),
            "max": float(lat.max()),
            "mean": float(lat.mean()),
        },
        "rss_bytes": {
            "baseline": baseline,
            "after_index": after_index,
            "peak": peak_rss_bytes(),
        },
        "floor_bound": ds.floor_bound,
    }


def main(argv: list[str]) -> int:
    request_path, result_path = Path(argv[0]), Path(argv[1])
    req = json.loads(request_path.read_text())
    result = measure(
        Config.model_validate(req["config"]),
        DatasetConfig.model_validate(req["spec"]),
        Path(req["feature_dir"]),
        Path(req["label_dir"]),
        req["batch_size"],
        req["order"],
        req["batches"],
        req.get("start", 0),
    )
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
