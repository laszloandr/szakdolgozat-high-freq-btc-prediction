"""One setting of the chunked-shuffle measurement, in a process of its own (ADR 0005 A7).

Run as `python -m hft.datasets.chunk_bench_worker <request.json> <result.json>`. Like
`bench_worker`, it imports neither torch nor the runner.

The setting reads `chunks` consecutive chunks of `chunk_days` training days. The days and the
order of the samples come only from (run seed, repetition, chunk size), never from the input or
the strategy, so every strategy and input of one repetition and chunk size reads the same samples
in the same order (`order_sha256` proves it). Within a chunk the samples are the epoch-0 training
decision points (training stride and offset) of its days, shuffled.

Strategies (the production `WindowDataset.read` serves every batch):
- `memmap`: the dataset's memmaps; the OS pages the data in and out.
- `preload`: before each chunk, its days' columns are read into RAM (`probes.read_npy`), then
  dropped after the chunk.
- `prefetch`: as `preload`, but a background thread reads the next chunk while the current one is
  consumed, so at most two chunks are held.

Before the clock starts, every file of the setting's days is evicted from the page cache. The
clock runs from the first load (or the first batch) to the last batch, so the initial load and
every chunk transition are inside the end-to-end throughput.
"""

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hft.config import Config, DatasetConfig
from hft.datasets import probes
from hft.datasets.bench_worker import peak_rss_bytes
from hft.datasets.splits import Split
from hft.datasets.windows import WindowDataset

Columns = dict[str, np.ndarray]


def chunk_day_plan(n_days: int, seed: int, rep: int, chunk_days: int, chunks: int) -> list:
    """Day indices (sorted) of each chunk: the first `chunks x chunk_days` days of a permutation
    of the split's days drawn from (seed, repetition)."""
    if chunk_days < 1 or chunks < 1 or chunk_days * chunks > n_days:
        raise ValueError(f"{chunks} chunks of {chunk_days} days need more than {n_days} days")
    order = np.random.default_rng(np.random.SeedSequence([seed, 2, rep])).permutation(n_days)
    return [np.sort(order[c * chunk_days : (c + 1) * chunk_days]) for c in range(chunks)]


@dataclass(frozen=True)
class Chunk:
    days: np.ndarray  # day indices into WindowDataset.days
    day_idx: np.ndarray  # int32, per sample
    rows: np.ndarray  # int64, per sample


def chunk_samples(ds: WindowDataset, plan: list, seed: int, rep: int) -> list[Chunk]:
    """Each chunk's epoch-0 training points, shuffled from (seed, repetition, chunk size, chunk)."""
    d, r = ds.train_points(epoch=0, shuffle=False)
    out = []
    for c, chunk_days in enumerate(plan):
        keep = np.isin(d, chunk_days)
        dc, rc = d[keep], r[keep]
        rng = np.random.default_rng(np.random.SeedSequence([seed, 3, rep, len(chunk_days), c]))
        perm = rng.permutation(len(rc))
        out.append(Chunk(days=chunk_days, day_idx=dc[perm], rows=rc[perm]))
    return out


def order_digest(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.day_idx.astype(np.int32).tobytes())
        h.update(c.rows.astype(np.int64).tobytes())
    return h.hexdigest()


class ChunkedDataset(WindowDataset):
    """The production dataset, serving the days in `held` from RAM and the rest from memmaps."""

    held: dict[int, Columns]

    def _day(self, k: int) -> Columns:
        held = self.__dict__.get("held")
        if held is not None and k in held:
            return held[k]
        return super()._day(k)

    def files(self, k: int) -> dict[str, Path]:
        """The files the dataset reads for day `k` (its memmaps' paths)."""
        return {c: Path(a.filename) for c, a in super()._day(k).items()}


class _Counter:
    """How many loaded chunks are alive at once (the prefetch holds at most two)."""

    def __init__(self) -> None:
        self.now = self.max = 0
        self._lock = threading.Lock()

    def add(self, n: int) -> None:
        with self._lock:
            self.now += n
            self.max = max(self.max, self.now)


def _load(ds: ChunkedDataset, days: np.ndarray, counter: _Counter) -> tuple[dict, int, float]:
    started = time.perf_counter()
    held, nbytes = {}, 0
    for k in days.tolist():
        cols = {c: probes.read_npy(p) for c, p in ds.files(k).items()}
        nbytes += sum(a.nbytes for a in cols.values())
        held[k] = cols
    counter.add(1)
    return held, nbytes, time.perf_counter() - started


def measure(
    cfg: Config,
    spec: DatasetConfig,
    feature_dir: Path,
    label_dir: Path,
    *,
    strategy: str,
    rep: int,
    chunk_days: int,
    chunks: int,
    batch_size: int,
    verify: bool = False,
) -> dict[str, Any]:
    """Build the train dataset and the plan, evict the setting's files, then time the chunks.

    With `verify`, a digest of every batch's values is kept (outside the batch latency, inside the
    end-to-end time; tests only)."""
    if strategy not in ("memmap", "preload", "prefetch"):
        raise ValueError(f"unknown strategy {strategy!r}")
    started = time.perf_counter()
    ds = ChunkedDataset(cfg, Split.TRAIN, feature_dir=feature_dir, label_dir=label_dir, spec=spec)
    index_s = time.perf_counter() - started
    epoch_points = len(ds.train_points(epoch=0, shuffle=False)[1])
    plan = chunk_day_plan(len(ds.days), cfg.run.seed, rep, chunk_days, chunks)
    work = chunk_samples(ds, plan, cfg.run.seed, rep)

    files = [p for c in plan for k in c.tolist() for p in ds.files(k).values()]
    before = [probes.resident_fraction(p) for p in files]
    for p in files:
        probes.evict(p)
    after = [probes.resident_fraction(p) for p in files]

    counter, latencies, per_chunk = _Counter(), [], []
    digest = hashlib.sha256() if verify else None
    pool = ThreadPoolExecutor(max_workers=1) if strategy == "prefetch" else None
    usage0 = probes.proc_rusage()
    t0 = time.perf_counter()
    pending = pool.submit(_load, ds, work[0].days, counter) if pool else None
    for i, chunk in enumerate(work):
        info: dict[str, Any] = {
            "days": [f"{ds.days[k]:%Y-%m-%d}" for k in chunk.days.tolist()],
            "samples": len(chunk.rows),
        }
        wait = time.perf_counter()
        if strategy == "preload":
            held, nbytes, load_s = _load(ds, chunk.days, counter)
        elif strategy == "prefetch":
            held, nbytes, load_s = pending.result()
            pending = (
                pool.submit(_load, ds, work[i + 1].days, counter) if i + 1 < len(work) else None
            )
        else:
            held, nbytes, load_s = {}, 0, None
        info["wait_s"] = time.perf_counter() - wait  # main thread blocked on the chunk's data
        info |= {"bytes": nbytes, "load_s": load_s}
        ds.held = held
        consume = time.perf_counter()
        n_batches = 0
        for lo in range(0, len(chunk.rows), batch_size):
            t = time.perf_counter()
            batch = ds.read(chunk.day_idx[lo : lo + batch_size], chunk.rows[lo : lo + batch_size])
            latencies.append(time.perf_counter() - t)
            n_batches += 1
            if digest is not None:
                for a in (batch.level, batch.aux, batch.y, batch.ts):
                    digest.update(np.ascontiguousarray(a).tobytes())
        info["consume_s"] = time.perf_counter() - consume
        info["batches"] = n_batches
        ds.held = {}
        if held:
            del held
            counter.add(-1)
        per_chunk.append(info)
    elapsed = time.perf_counter() - t0
    usage1 = probes.proc_rusage()
    if pool:
        pool.shutdown()

    samples = sum(c["samples"] for c in per_chunk)
    first_wait = per_chunk[0]["wait_s"]
    if strategy == "prefetch":  # the first load is exposed once per epoch; the rest overlap
        est = first_wait + epoch_points * (elapsed - first_wait) / samples
        method = "first wait + epoch points x (elapsed - first wait) / samples"
    else:
        est = epoch_points * elapsed / samples
        method = "epoch points x elapsed / samples"
    lat = np.array(latencies)
    hide = [per_chunk[i]["wait_s"] / per_chunk[i - 1]["batches"] for i in range(1, len(per_chunk))]
    nbytes = [c["bytes"] for c in per_chunk]
    pairs = [a + b for a, b in zip(nbytes, nbytes[1:], strict=False)]
    held_bytes = max(pairs if strategy == "prefetch" and pairs else nbytes)
    rusage = {"peak_rss_bytes": peak_rss_bytes()}
    if usage0 and usage1:
        rusage |= {
            "lifetime_max_phys_footprint_bytes": usage1["lifetime_max_phys_footprint"],
            "disk_bytes_read": usage1["diskio_bytesread"] - usage0["diskio_bytesread"],
            "pageins": usage1["pageins"] - usage0["pageins"],
        }
    known_before = [x for x in before if x is not None]
    known_after = [x for x in after if x is not None]
    return {
        "strategy": strategy,
        "rep": rep,
        "chunk_days": chunk_days,
        "chunks": chunks,
        "batch_size": batch_size,
        "window": spec.window,
        "stride": spec.train_stride,
        "order_sha256": order_digest(work),
        "data_sha256": digest.hexdigest() if digest else None,
        "index_s": index_s,
        "epoch_points": epoch_points,
        "samples": samples,
        "batches": len(latencies),
        "elapsed_s": elapsed,
        "samples_per_s": samples / elapsed,
        "est_train_epoch_s": est,
        "est_method": method,
        "first_wait_s": first_wait,
        "latency_s": {
            "first": float(lat[0]),
            "p50": float(np.quantile(lat, 0.50)),
            "p95": float(np.quantile(lat, 0.95)),
            "p99": float(np.quantile(lat, 0.99)),
            "max": float(lat.max()),
            "mean": float(lat.mean()),
        },
        "per_chunk": per_chunk,
        # the model time per batch at which every later chunk's load would have been hidden
        "hide_loads_with_model_s_per_batch": max(hide) if strategy == "prefetch" and hide else None,
        "chunks_held_max": counter.max,
        "held_bytes_max": held_bytes,
        "page_cache": {
            "files": len(files),
            "resident_before_evict": float(np.mean(known_before)) if known_before else None,
            "resident_after_evict": float(np.mean(known_after)) if known_after else None,
        },
        "rusage": rusage,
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
        strategy=req["strategy"],
        rep=req["rep"],
        chunk_days=req["chunk_days"],
        chunks=req["chunks"],
        batch_size=req["batch_size"],
        verify=req.get("verify", False),
    )
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
