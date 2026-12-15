"""Batch preparation on several threads, delivered in order (ADR 0005 A9, decision 32)."""

import gc
import hashlib
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import window_factory as wf

from hft.datasets.producer import ProducerStats, produce
from hft.datasets.splits import Split
from hft.datasets.windows import Batch, TrainChunk, WindowDataset
from hft.features.represent import MODEL_AUX

BATCH = 7


@pytest.fixture
def ds(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path)
    cfg = wf.config(tmp_path, window=20, stride=2, price="bps", volume="log1p", aux=MODEL_AUX)
    return WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)


def digests(batches) -> list[str]:
    out = []
    for b in batches:
        h = hashlib.sha256()
        for a in (b.level, b.aux, b.y, b.ts, b.day):
            h.update(str(a.dtype).encode() + str(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
        out.append(h.hexdigest())
    return out


def reference(ds, chunks) -> list[str]:
    """The batches read one by one from the memmaps, in the chunks' order."""
    return digests(
        ds.read(c.day_idx[lo : lo + BATCH], c.rows[lo : lo + BATCH])
        for c in chunks
        for lo in range(0, len(c.rows), BATCH)
    )


def batch_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("hft-batch")]


@pytest.mark.parametrize("threads", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("depth", [1, 3, 16])
def test_batches_are_byte_identical_and_in_order_for_any_thread_count(ds, threads, depth):
    chunks = ds.train_chunks(0)
    stats = ProducerStats()
    got = digests(produce(ds, chunks, BATCH, threads=threads, queue_depth=depth, stats=stats))
    assert got == reference(ds, chunks)
    assert len(got) > 3 * max(depth, 1)  # enough batches for the queue to fill
    n = len(got)
    assert len(stats.read_s) == len(stats.wait_s) == len(stats.starved) == n
    assert len(stats.load_s) == len(stats.chunk_starts) == len(chunks)
    assert stats.chunk_starts[0] == 0
    assert stats.chunks_held_max == 1
    if threads:
        assert 1 <= stats.in_flight_max <= depth
    assert not batch_threads()  # the pool is shut down when the epoch ends


def test_the_inline_reference_computes_in_the_calling_thread(ds):
    seen = set()
    original = ds.read

    def spy(*a, **kw):
        seen.add(threading.current_thread().name)
        return original(*a, **kw)

    ds.read = spy
    list(produce(ds, ds.train_chunks(0), BATCH, threads=0, queue_depth=1))
    assert seen == {threading.current_thread().name}
    seen.clear()
    list(produce(ds, ds.train_chunks(0), BATCH, threads=2, queue_depth=4))
    assert seen and all(name.startswith("hft-batch") for name in seen)


def test_a_failure_in_a_worker_reaches_the_consumer_and_stops_the_pool(ds):
    original, calls, lock = ds.read, [0], threading.Lock()

    def failing(*a, **kw):
        with lock:
            calls[0] += 1
            if calls[0] == 5:
                raise RuntimeError("broken batch")
        return original(*a, **kw)

    ds.read = failing
    with pytest.raises(RuntimeError, match="broken batch"):
        list(produce(ds, ds.train_chunks(0), BATCH, threads=4, queue_depth=8))
    assert not batch_threads()


def test_a_consumer_that_stops_early_leaves_no_thread_running(ds):
    gen = produce(ds, ds.train_chunks(0), BATCH, threads=4, queue_depth=8)
    next(gen)
    next(gen)
    gen.close()
    assert not batch_threads()


@pytest.mark.parametrize(("threads", "depth"), [(-1, 4), (2, 0)])
def test_invalid_thread_counts_and_queue_depths_are_refused(ds, threads, depth):
    with pytest.raises(ValueError):
        list(produce(ds, ds.train_chunks(0), BATCH, threads=threads, queue_depth=depth))


# --- what the recorded numbers mean (validity review of A9, W1 and S7) -------------------------


class _Slow:
    """A stand-in dataset: a chunk load and a batch read that only take time (no GIL held)."""

    def __init__(self, load_s: float, read_s: float):
        self.load_s, self.read_s = load_s, read_s

    def load_chunk(self, members, pool=None):
        time.sleep(self.load_s)
        return object()

    def read(self, day_idx, rows, data=None):
        time.sleep(self.read_s)
        return Batch(
            level=np.zeros(0), aux=np.zeros(0), y=np.asarray(rows), ts=np.asarray(rows), day=day_idx
        )


def _chunks(n_chunks: int, batches: int) -> list[TrainChunk]:
    return [
        TrainChunk(
            days=np.array([c]),
            day_idx=np.full(batches, c, np.int32),
            rows=np.arange(batches, dtype=np.int64),
        )
        for c in range(n_chunks)
    ]


def _steady(stats: ProducerStats) -> list[bool]:
    starts = set(stats.chunk_starts)
    return [s for i, s in enumerate(stats.starved) if i not in starts]


def test_a_chunk_switch_waits_at_least_for_the_chunk_load():
    stats = ProducerStats()
    for _ in produce(_Slow(0.03, 0.002), _chunks(2, 6), 1, threads=2, queue_depth=3, stats=stats):
        pass
    assert stats.chunk_starts == [0, 6]
    for start, load in zip(stats.chunk_starts, stats.load_s, strict=True):
        assert stats.wait_s[start] >= load >= 0.03


def test_with_a_slow_consumer_the_threads_keep_the_queue_full():
    # a consumer slower than read time / threads finds every batch ready within a chunk
    stats = ProducerStats()
    for _ in produce(_Slow(0.0, 0.005), _chunks(1, 30), 1, threads=4, queue_depth=5, stats=stats):
        time.sleep(0.02)
    steady = _steady(stats)
    assert sum(steady) / len(steady) <= 0.2


def test_with_an_instant_consumer_starvation_is_no_scaling_signal():
    # data only (phase 5): the consumer takes each batch at once, so it waits even when the
    # threads scale perfectly; throughput and speed-up are the scaling signal (ADR 0005 A9)
    stats = ProducerStats()
    for _ in produce(_Slow(0.0, 0.005), _chunks(1, 30), 1, threads=4, queue_depth=5, stats=stats):
        pass
    steady = _steady(stats)
    assert sum(steady) / len(steady) >= 0.3


def test_the_batch_day_index_is_not_a_view_of_the_epoch_plan(ds):
    chunk = ds.train_chunks(0)[0]
    batch = next(iter(produce(ds, [chunk], BATCH, threads=0, queue_depth=1)))
    before = chunk.day_idx.copy()
    batch.day[:] = -1
    assert np.array_equal(chunk.day_idx, before)


def test_the_previous_chunk_is_released_before_the_next_one_is_loaded(ds):
    # A8: one chunk (about 5 GB on real data) in memory at a time
    refs, original = [], ds.load_chunk

    def spy(members, pool=None):
        gc.collect()
        assert all(r() is None for r in refs), "the previous chunk is still referenced"
        data = original(members, pool=pool)
        refs.append(weakref.ref(data.level))
        return data

    ds.load_chunk = spy
    for threads in (0, 4):
        refs.clear()
        for _ in produce(ds, ds.train_chunks(0), BATCH, threads=threads, queue_depth=8):
            pass
        assert len(refs) == 2


def test_the_chunk_is_normalised_on_the_producer_threads(ds):
    # ADR 0005 A10: the load normalises the chunk's days on the same threads, inline without any
    seen, original = [], ds.load_chunk

    def spy(members, pool=None):
        seen.append(pool)
        return original(members, pool=pool)

    ds.load_chunk = spy
    for _ in produce(ds, ds.train_chunks(0)[:1], BATCH, threads=0, queue_depth=1):
        pass
    for _ in produce(ds, ds.train_chunks(0)[:1], BATCH, threads=3, queue_depth=4):
        pass
    assert seen[0] is None
    assert isinstance(seen[1], ThreadPoolExecutor)
