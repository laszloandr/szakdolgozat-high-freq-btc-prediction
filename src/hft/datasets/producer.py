"""Training batches prepared on several threads, delivered in order (ADR 0005 A9, decision 32).

`produce` walks the chunks of a training epoch (ADR 0005 A8). For each chunk it reads the chunk's
days into RAM and normalises their rows (A10; on the pool's threads, one day each, when there is a
pool), then prepares the chunk's batches with `WindowDataset.read`, which gathers their windows:
- `threads = 0`: in the calling thread, one after the other (the inline reference);
- `threads ≥ 1`: on a `ThreadPoolExecutor` whose threads share the loaded chunk. At most
  `queue_depth` batches are submitted and not yet handed out, because the executor's own queue is
  unbounded; the batches are handed out in the order they were submitted, so every thread count
  gives the same batches in the same order.

A chunk is dropped once its last batch is handed out, before the next one is loaded (no prefetch,
A8). The batches are new arrays, never views of the chunk or of the epoch plan, and the loaded
chunk is read-only. Every thread runs the same `read`, so precision is unchanged: float64 inside,
float32 out.

While the consumer holds a batch, `queue_depth - 1` batches are in flight, so a depth above the
thread count keeps every thread busy. A consumer that stops early, or raises between batches, closes
the generator (`contextlib.closing` or `finally: gen.close()`): that shuts the pool down and
releases the chunk at once instead of at garbage collection.

`ProducerStats` records, per batch, the time `read` took (`read_s`), how long the consumer waited
from asking for the batch to receiving it (`wait_s`; for a chunk's first batch this includes the
chunk's load) and whether the batch was not ready when asked (`starved`); per chunk the load time
and the index of its first batch (`chunk_starts`).
"""

import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from hft.datasets.windows import Batch, ChunkData, TrainChunk, WindowDataset

THREAD_PREFIX = "hft-batch"


@dataclass
class ProducerStats:
    read_s: list[float] = field(default_factory=list)
    wait_s: list[float] = field(default_factory=list)
    starved: list[bool] = field(default_factory=list)
    load_s: list[float] = field(default_factory=list)
    chunk_starts: list[int] = field(default_factory=list)
    in_flight_max: int = 0
    chunks_held_max: int = 0


def _timed_read(
    ds: WindowDataset, day_idx: np.ndarray, rows: np.ndarray, data: ChunkData
) -> tuple[Batch, float]:
    started = time.perf_counter()
    batch = ds.read(day_idx, rows, data=data)
    return batch, time.perf_counter() - started


def produce(
    ds: WindowDataset,
    chunks: Sequence[TrainChunk],
    batch_size: int,
    *,
    threads: int,
    queue_depth: int,
    stats: ProducerStats | None = None,
) -> Iterator[Batch]:
    """The batches of `chunks`, in order; see the module docstring."""
    if threads < 0:
        raise ValueError(f"threads must be 0 (inline) or positive, got {threads}")
    if queue_depth < 1:
        raise ValueError(f"queue_depth must be positive, got {queue_depth}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    stats = stats if stats is not None else ProducerStats()
    pool = ThreadPoolExecutor(threads, thread_name_prefix=THREAD_PREFIX) if threads else None
    held = 0
    try:
        asked = time.perf_counter()  # when the consumer asked for the next batch
        for chunk in chunks:
            started = time.perf_counter()
            data = ds.load_chunk(chunk.days, pool=pool)
            stats.load_s.append(time.perf_counter() - started)
            held += 1
            stats.chunks_held_max = max(stats.chunks_held_max, held)
            stats.chunk_starts.append(len(stats.wait_s))
            jobs = [
                (chunk.day_idx[lo : lo + batch_size], chunk.rows[lo : lo + batch_size])
                for lo in range(0, len(chunk.rows), batch_size)
            ]
            if pool is None:
                for d, r in jobs:
                    batch, read_s = _timed_read(ds, d, r, data)
                    stats.read_s.append(read_s)
                    stats.starved.append(True)  # the consumer computes it: it always waits
                    stats.wait_s.append(time.perf_counter() - asked)
                    yield batch
                    asked = time.perf_counter()
            else:
                pending: deque[Future] = deque()
                nxt = 0
                while nxt < len(jobs) or pending:
                    while nxt < len(jobs) and len(pending) < queue_depth:
                        pending.append(pool.submit(_timed_read, ds, *jobs[nxt], data))
                        nxt += 1
                    stats.in_flight_max = max(stats.in_flight_max, len(pending))
                    future = pending.popleft()
                    stats.starved.append(not future.done())
                    batch, read_s = future.result()
                    stats.read_s.append(read_s)
                    stats.wait_s.append(time.perf_counter() - asked)
                    yield batch
                    asked = time.perf_counter()
            del data
            held -= 1
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
