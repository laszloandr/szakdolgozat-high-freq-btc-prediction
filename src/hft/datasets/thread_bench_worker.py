"""One setting of the thread benchmark, in a process of its own (ADR 0005 A9, decision 32).

Run as `python -m hft.datasets.thread_bench_worker <request.json> <result.json>`. Like the other
bench workers it imports neither torch nor the runner.

The setting reads the first `chunks` chunks of training epoch `rep` (the production order of
ADR 0005 A8) through `hft.datasets.producer.produce` with `threads` threads (0: the inline
reference) and the consumer taking each batch at once, so the measurement is the data path alone.
The samples and their order depend only on (run seed, repetition), never on the thread count
(`order_sha256` proves it).

Before the clock starts, every file of the setting's days is evicted from the page cache. The clock
runs from the first chunk load to the last batch, so loads and the chunk switch are inside the
end-to-end throughput. CPU time (user and system, every thread of the process) is taken around
the same span.
"""

import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from hft.config import Config, DatasetConfig
from hft.datasets import probes
from hft.datasets.bench_worker import peak_rss_bytes
from hft.datasets.producer import ProducerStats, produce
from hft.datasets.splits import Split
from hft.datasets.windows import TrainChunk, WindowDataset


def order_digest(chunks: list[TrainChunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.day_idx.astype(np.int32).tobytes())
        h.update(c.rows.astype(np.int64).tobytes())
    return h.hexdigest()


def _quantiles(values: list[float]) -> dict[str, float]:
    a = np.array(values)
    return {
        "first": float(a[0]),
        "p50": float(np.quantile(a, 0.50)),
        "p95": float(np.quantile(a, 0.95)),
        "p99": float(np.quantile(a, 0.99)),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }


def _starvation(st: ProducerStats) -> dict[str, Any]:
    switches = set(st.chunk_starts)
    steady = [w for i, w in enumerate(st.wait_s) if i not in switches]
    steady_starved = [s for i, s in enumerate(st.starved) if i not in switches]
    return {
        # every batch, chunk switches included
        "count": int(sum(st.starved)),
        "share": float(np.mean(st.starved)),
        "wait_s_total": float(sum(st.wait_s)),
        # within chunks only: what the threads leave the consumer waiting
        "steady_count": int(sum(steady_starved)),
        "steady_share": float(np.mean(steady_starved)) if steady_starved else None,
        "steady_wait_s_total": float(sum(steady)),
        "steady_wait_s": _quantiles(steady) if steady else None,
        # the first batch of each chunk: its load plus its preparation
        "chunk_switch_wait_s": [float(st.wait_s[i]) for i in st.chunk_starts],
    }


def measure(
    cfg: Config,
    spec: DatasetConfig,
    feature_dir: Path,
    label_dir: Path,
    *,
    threads: int,
    rep: int,
    chunks: int,
    batch_size: int,
    queue_depth: int,
    verify: bool = False,
) -> dict[str, Any]:
    """Build the train dataset, take the epoch's first chunks, evict their files, then time them.

    With `verify`, a digest of every batch's values is kept (inside the end-to-end time; tests
    only)."""
    started = time.perf_counter()
    ds = WindowDataset(cfg, Split.TRAIN, feature_dir=feature_dir, label_dir=label_dir, spec=spec)
    index_s = time.perf_counter() - started
    epoch = ds.train_chunks(rep)
    if chunks > len(epoch):
        raise ValueError(f"epoch {rep} has {len(epoch)} chunks; the setting reads {chunks}")
    work = epoch[:chunks]
    epoch_points = sum(len(c.rows) for c in epoch)

    files = [p for c in work for k in c.days.tolist() for p in ds.files(k).values()]
    before = [probes.resident_fraction(p) for p in files]
    for p in files:
        probes.evict(p)
    after = [probes.resident_fraction(p) for p in files]

    stats = ProducerStats()
    digest = hashlib.sha256() if verify else None
    samples = batches = 0
    cpu0 = resource.getrusage(resource.RUSAGE_SELF)
    usage0 = probes.proc_rusage()
    t0 = time.perf_counter()
    for batch in produce(
        ds, work, batch_size, threads=threads, queue_depth=queue_depth, stats=stats
    ):
        samples += len(batch.y)
        batches += 1
        if digest is not None:
            for a in (batch.level, batch.aux, batch.y, batch.ts, batch.day):
                digest.update(np.ascontiguousarray(a).tobytes())
    elapsed = time.perf_counter() - t0
    cpu1 = resource.getrusage(resource.RUSAGE_SELF)
    usage1 = probes.proc_rusage()

    user = cpu1.ru_utime - cpu0.ru_utime
    system = cpu1.ru_stime - cpu0.ru_stime
    rusage: dict[str, Any] = {"peak_rss_bytes": peak_rss_bytes()}
    if usage0 and usage1:
        rusage |= {
            "lifetime_max_phys_footprint_bytes": usage1["lifetime_max_phys_footprint"],
            "disk_bytes_read": usage1["diskio_bytesread"] - usage0["diskio_bytesread"],
            "pageins": usage1["pageins"] - usage0["pageins"],
        }
    known_before = [x for x in before if x is not None]
    known_after = [x for x in after if x is not None]
    return {
        "threads": threads,
        "queue_depth": queue_depth,
        "rep": rep,
        "chunks": chunks,
        "batch_size": batch_size,
        "window": spec.window,
        "stride": spec.train_stride,
        "train_chunk_days": spec.train_chunk_days,
        "chunk_days": [[f"{ds.days[k]:%Y-%m-%d}" for k in c.days.tolist()] for c in work],
        "order_sha256": order_digest(work),
        "data_sha256": digest.hexdigest() if digest else None,
        "index_s": index_s,
        "epoch_points": epoch_points,
        "samples": samples,
        "batches": batches,
        "elapsed_s": elapsed,
        "samples_per_s": samples / elapsed,
        "est_train_epoch_s": epoch_points * elapsed / samples,
        "est_method": "epoch points x elapsed / samples",
        "latency_s": _quantiles(stats.read_s),  # one batch's preparation, in its thread
        "starvation": _starvation(stats),
        "per_chunk_load_s": stats.load_s,
        "in_flight_max": stats.in_flight_max if threads else None,
        "chunks_held_max": stats.chunks_held_max,
        "cpu": {"user_s": user, "system_s": system, "cores_used": (user + system) / elapsed},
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
        threads=req["threads"],
        rep=req["rep"],
        chunks=req["chunks"],
        batch_size=req["batch_size"],
        queue_depth=req["queue_depth"],
        verify=req.get("verify", False),
    )
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
