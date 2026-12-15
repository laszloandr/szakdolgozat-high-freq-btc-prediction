"""Chunked training order with preloaded, normalised days (ADR 0005 A8, A10; decision 29 as
amended)."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pytest
import window_factory as wf

from hft.datasets.splits import Split
from hft.datasets.windows import DatasetError, TrainChunk, WindowDataset, chunk_plan
from hft.features.represent import MODEL_AUX


def dataset(tmp_path, **kw):
    fdir, ldir = wf.write_caches(tmp_path)
    cfg = wf.config(tmp_path, window=20, **kw)
    return WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)


def pairs(day_idx, rows):
    return list(zip(day_idx.tolist(), rows.tolist(), strict=True))


# --- the plan of days -----------------------------------------------------------------------


def test_452_days_in_chunks_of_at_most_64_give_eight_even_chunks():
    # the developer's remainder rule (2026-12-14): ceil(n / 64) chunks, as even as possible
    plan = chunk_plan(452, 64, seed=7, epoch=0)
    assert sorted(len(c) for c in plan) == [56] * 4 + [57] * 4
    days = np.concatenate(plan)
    assert len(days) == 452 and set(days.tolist()) == set(range(452))
    assert all((np.diff(c) > 0).all() for c in plan)  # sorted within a chunk


@pytest.mark.parametrize(
    ("n", "c", "sizes"),
    [(448, 64, [64] * 7), (4, 64, [4]), (64, 64, [64]), (65, 64, [32, 33]), (5, 1, [1] * 5)],
)
def test_no_chunk_exceeds_the_chunk_size_and_no_day_is_lost(n, c, sizes):
    plan = chunk_plan(n, c, seed=0, epoch=0)
    assert sorted(len(x) for x in plan) == sorted(sizes)
    assert sorted(np.concatenate(plan).tolist()) == list(range(n))


def test_the_plan_comes_from_the_seed_and_the_epoch():
    a = chunk_plan(452, 64, seed=7, epoch=3)
    b = chunk_plan(452, 64, seed=7, epoch=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    for other in (chunk_plan(452, 64, seed=7, epoch=4), chunk_plan(452, 64, seed=8, epoch=3)):
        assert any(not np.array_equal(x, y) for x, y in zip(a, other, strict=True))


@pytest.mark.parametrize(("n", "c"), [(0, 64), (10, 0)])
def test_an_empty_split_or_a_zero_chunk_size_is_refused(n, c):
    with pytest.raises(ValueError):
        chunk_plan(n, c, seed=0, epoch=0)


# --- the epoch's chunks ----------------------------------------------------------------------


def test_the_chunks_of_an_epoch_hold_each_of_its_training_points_exactly_once(tmp_path):
    ds = dataset(tmp_path, chunk_days=3)
    for epoch in range(3):
        chunks = ds.train_chunks(epoch)
        assert all(isinstance(c, TrainChunk) for c in chunks)
        seen = [p for c in chunks for p in pairs(c.day_idx, c.rows)]
        expected = pairs(*ds.train_points(epoch, shuffle=False))
        assert len(seen) == len(set(seen)) == len(expected)
        assert set(seen) == set(expected)


def test_a_chunk_reads_only_its_own_days_and_is_shuffled_within(tmp_path):
    ds = dataset(tmp_path, chunk_days=2)
    chunks = ds.train_chunks(0)
    assert [len(c.days) for c in chunks] == [2, 2]  # 4 train days
    assert sorted(np.concatenate([c.days for c in chunks]).tolist()) == [0, 1, 2, 3]
    for c in chunks:
        assert set(np.unique(c.day_idx).tolist()) <= set(c.days.tolist())
        key = c.day_idx.astype(np.int64) * 10**9 + c.rows
        assert not (np.diff(key) > 0).all()  # not in time order


def test_a_cycle_of_stride_epochs_still_uses_every_valid_point_exactly_once(tmp_path):
    # decision 19 holds through the chunks: the offset of an epoch is unchanged
    ds = dataset(tmp_path, chunk_days=2)
    seen = [p for e in range(5) for c in ds.train_chunks(e) for p in pairs(c.day_idx, c.rows)]
    assert len(seen) == len(set(seen)) == len(ds)
    assert set(seen) == set(pairs(*ds.eval_points()))


def test_the_chunk_order_is_reproducible_from_the_seed_and_the_epoch(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path)

    def order(seed, epoch):
        cfg = wf.config(tmp_path, window=20, seed=seed)
        ds = WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)
        return [p for c in ds.train_chunks(epoch) for p in pairs(c.day_idx, c.rows)]

    assert order(0, 1) == order(0, 1)
    assert order(0, 1) != order(0, 6)  # another epoch
    assert order(0, 1) != order(3, 1)


def test_chunks_exist_only_on_the_train_split(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path)
    ds = WindowDataset(wf.config(tmp_path), Split.VAL, feature_dir=fdir, label_dir=ldir)
    with pytest.raises(DatasetError, match="train"):
        ds.train_chunks(0)


# --- preloaded days ----------------------------------------------------------------------------


def assert_same(a, b):
    for name in ("level", "aux", "y", "ts", "day"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape, name
        assert x.tobytes() == y.tobytes(), name


def holes_and_segments(day):
    # 600 points: a 30 s hole (150 points) at 200-350 and a segment change at 450
    return 600, wf.block_ids(600, holes=[(200, 350)], starts=[450])


@pytest.mark.parametrize("price", ["raw", "ticks", "bps"])
@pytest.mark.parametrize("volume", ["raw", "log1p"])
@pytest.mark.parametrize("aux", [(), MODEL_AUX])
def test_reading_from_a_loaded_chunk_equals_reading_from_the_memmaps(tmp_path, price, volume, aux):
    # ADR 0005 A10: the chunk holds every row normalised once; a batch gathers its windows. The
    # values are bitwise those of the per-window reading from the memmaps (the reference).
    fdir, ldir = wf.write_caches(tmp_path, holes_and_segments)
    cfg = wf.config(tmp_path, window=20, price=price, volume=volume, aux=aux, chunk_days=2)
    ds = WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)
    for chunk in ds.train_chunks(0):
        data = ds.load_chunk(chunk.days)
        assert data.days.tolist() == chunk.days.tolist()
        for a in (data.level, data.aux, data.y, data.ts):
            assert type(a) is np.ndarray  # in RAM, not memmaps
        # batches mixing both days, every point of the chunk once
        for lo in range(0, len(chunk.rows), 13):
            d, r = chunk.day_idx[lo : lo + 13], chunk.rows[lo : lo + 13]
            assert_same(ds.read(d, r, data=data), ds.read(d, r))


def plain_long(day):
    return 1700, wf.block_ids(1700)


def test_the_five_minute_window_reads_the_same_from_a_chunk(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path, plain_long)
    cfg = wf.config(tmp_path, window=1500, price="bps", volume="log1p", aux=MODEL_AUX)
    ds = WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)
    chunk = ds.train_chunks(0)[0]
    data = ds.load_chunk(chunk.days)
    d, r = chunk.day_idx[:7], chunk.rows[:7]
    a = ds.read(d, r, data=data)
    assert a.level.shape == (7, 1500, 40) and a.aux.shape == (7, 1500, len(MODEL_AUX))
    assert_same(a, ds.read(d, r))


def test_edge_batches_from_a_chunk(tmp_path):
    ds = dataset(tmp_path, chunk_days=2, price="ticks", volume="log1p", aux=MODEL_AUX)
    chunk = ds.train_chunks(0)[0]
    data = ds.load_chunk(chunk.days)
    d, r = ds.eval_points()
    first, last = chunk.days[0], chunk.days[-1]
    cases = [
        (d[:0], r[:0]),  # empty
        (d[d == first][:1], r[d == first][:1]),  # one sample, the first point of the first day
        (d[d == last][-1:], r[d == last][-1:]),  # the last point of the last day
        (np.repeat(d[d == first][:1], 3), np.repeat(r[d == first][:1], 3)),  # repeated point
    ]
    for dd, rr in cases:
        assert_same(ds.read(dd, rr, data=data), ds.read(dd, rr))


def test_a_chunk_loaded_on_threads_equals_one_loaded_inline(tmp_path):
    ds = dataset(tmp_path, chunk_days=4, price="bps", volume="log1p", aux=MODEL_AUX)
    days = ds.train_chunks(0)[0].days
    a = ds.load_chunk(days)
    with ThreadPoolExecutor(3) as pool:
        b = ds.load_chunk(days, pool=pool)
    for name in ("days", "start", "level", "aux", "y", "ts", "valid"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), name
    assert (
        a.nbytes
        == b.nbytes
        == sum(getattr(a, n).nbytes for n in ("days", "start", "level", "aux", "y", "ts", "valid"))
    )


def load(ds, members, threads):
    if not threads:
        return ds.load_chunk(np.asarray(members))
    with ThreadPoolExecutor(threads) as pool:
        return ds.load_chunk(np.asarray(members), pool=pool)


def two_day_chunk(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path, holes_and_segments)
    cfg = wf.config(tmp_path, window=20, chunk_days=2)
    ds = WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)
    chunk = ds.train_chunks(0)[0]
    return ds, chunk, ds.load_chunk(chunk.days)


@pytest.mark.parametrize(
    ("row", "why"),
    [
        (360, "window covers the end of the hole"),
        (455, "window covers the segment start"),
        (599, "the day's last point has no label"),
        (600, "past the day's last row"),
        (-1, "a negative row"),
    ],
)
def test_a_chunk_refuses_a_row_that_is_not_a_valid_decision_point(tmp_path, row, why):
    ds, chunk, data = two_day_chunk(tmp_path)
    k = int(chunk.days[0])
    with pytest.raises(DatasetError, match=f"{ds.days[k]}.*not a valid decision point"):
        ds.read(np.array([k]), np.array([row]), data=data)


def test_a_row_past_a_day_s_end_never_reads_a_valid_row_of_the_neighbouring_day(tmp_path):
    # D3 at the day boundaries of the concatenated chunk: both rows land on a valid point of the
    # other day, which a missing range check would serve silently
    ds, chunk, data = two_day_chunk(tmp_path)
    first, second = (int(k) for k in chunk.days)
    d, r = ds.eval_points()
    n = 600  # rows a day in this layout
    past_end = n + int(r[d == second][0])  # day `first`, lands on the second day's first point
    before_start = int(r[d == first][-1]) - n  # day `second`, lands on the first day's last point
    for k, row in ((first, past_end), (second, before_start)):
        with pytest.raises(DatasetError, match=f"{ds.days[k]}.*not a valid decision point"):
            ds.read(np.array([k]), np.array([row]), data=data)


def poisoned(tmp_path, column, row, value, aux):
    """A cache whose day 2025-05-07 has `value` at `row` of `column`, the statistics from the clean
    values; the dataset and the day's index."""
    fdir, ldir = wf.write_caches(tmp_path)
    day = date(2025, 5, 7)
    path = fdir / f"date={day:%Y-%m-%d}" / f"{column}.npy"
    x = np.load(path)
    x[row] = value
    np.save(path, x)
    cfg = wf.config(tmp_path, window=20, aux=aux)
    ds = WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)
    return ds, ds.days.index(day), day


@pytest.mark.parametrize("threads", [0, 3])
@pytest.mark.parametrize(
    ("column", "row", "value", "aux", "probe"),
    [
        ("net_ofi", 150, np.inf, ("net_ofi",), 155),  # a decision point inside valid windows
        ("net_ofi", 5, np.inf, ("net_ofi",), 22),  # only inside windows (j = 20 … 24), no point
        ("price", 0, 0, ("mid_return",), 20),  # the row before the first window, via mid_return
    ],
)
def test_a_non_finite_input_in_a_valid_window_fails_when_the_chunk_is_loaded(
    tmp_path, threads, column, row, value, aux, probe
):
    ds, k, day = poisoned(tmp_path, column, row, value, aux)
    with pytest.raises(DatasetError, match=f"{day}.*non-finite"):
        load(ds, [k], threads)
    with pytest.raises(DatasetError, match=f"{day}.*non-finite"):  # the reference agrees
        ds.read(np.array([k]), np.array([probe]))


def test_an_undefined_value_outside_every_valid_window_is_not_an_error(tmp_path):
    # the last rows have no label (horizon), so no valid window covers row 299
    ds, k, _ = poisoned(tmp_path, "net_ofi", 299, np.nan, ("net_ofi",))
    data = ds.load_chunk(np.array([k]))
    assert not data.valid[299] and np.isnan(data.aux[299, 0])
    d, r = ds.eval_points()
    assert np.isfinite(ds.read(d[d == k], r[d == k], data=data).aux).all()


def test_duplicate_or_unsorted_days_load_the_same_chunk(tmp_path):
    ds = dataset(tmp_path, chunk_days=4, price="bps", volume="log1p", aux=MODEL_AUX)
    a, b = ds.load_chunk(np.array([1, 3])), ds.load_chunk(np.array([3, 1, 1]))
    for name in ("days", "start", "level", "aux", "y", "ts", "valid"):
        assert getattr(a, name).tobytes() == getattr(b, name).tobytes(), name


def test_an_undefined_aux_sigma_fails_when_the_dataset_is_built(tmp_path):
    # like a zero level σ: a data error found before any sample is read
    fdir, ldir = wf.write_caches(tmp_path)
    path = fdir / "stats" / "2025-05-04.json"
    stats = json.loads(path.read_text())
    stats["aux:net_ofi"]["m2"] = float("nan")
    path.write_text(json.dumps(stats))
    cfg = wf.config(tmp_path, window=20, aux=("net_ofi",))
    with pytest.raises(DatasetError, match="net_ofi.*σ"):
        WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)


def test_a_day_outside_the_loaded_chunk_is_refused(tmp_path):
    ds = dataset(tmp_path, chunk_days=2)
    first, second = ds.train_chunks(0)
    data = ds.load_chunk(first.days)
    with pytest.raises(DatasetError, match="not in the loaded chunk"):
        ds.read(second.day_idx[:4], second.rows[:4], data=data)


def test_loading_a_day_outside_the_split_is_refused(tmp_path):
    ds = dataset(tmp_path)
    with pytest.raises(DatasetError, match="outside"):
        ds.load_chunk(np.array([0, 4]))


def test_a_loaded_chunk_is_read_only(tmp_path):
    # the threads share it; a write would corrupt later batches (the memmaps were read-only too)
    ds = dataset(tmp_path)
    data = ds.load_chunk(np.array([0]))
    for name in ("days", "start", "level", "aux", "y", "ts", "valid"):
        a = getattr(data, name)
        with pytest.raises(ValueError, match="read-only"):
            a.reshape(-1)[:1] = 1


@pytest.mark.parametrize("threads", [0, 3])
def test_a_day_file_replaced_after_the_index_was_built_is_refused(tmp_path, threads):
    ds = dataset(tmp_path)
    path = ds.files(1)["ts"]
    np.save(path, np.load(path)[:-1])
    with pytest.raises(DatasetError, match="changed"):
        load(ds, [0, 1], threads)


@pytest.mark.parametrize("column", ["y", "block"])
def test_a_label_or_block_file_replaced_with_the_same_length_is_refused(tmp_path, column):
    # a valid point of the index must still be labelled and usable in the loaded files
    ds = dataset(tmp_path)
    path = ds.files(1)[column]
    x = np.load(path)
    d, r = ds.eval_points()
    x[r[d == 1][0]] = -1
    tmp = path.with_suffix(".new.npy")
    np.save(tmp, x)
    os.replace(tmp, path)  # a new file; the dataset's memmap keeps the old one
    with pytest.raises(DatasetError, match="changed"):
        ds.load_chunk(np.array([1]))


def test_the_rows_of_a_chunk_do_not_depend_on_the_window(tmp_path):
    # separation of concerns (ADR 0005 A10, F): the row-level arrays come from the representation
    # and the normalisation only; the window is the sampler's, and only `valid` follows it
    fdir, ldir = wf.write_caches(tmp_path, holes_and_segments)
    loaded = []
    for window in (20, 50, 150):  # every one has valid points in this layout
        cfg = wf.config(tmp_path, window=window, price="bps", volume="log1p", aux=MODEL_AUX)
        ds = WindowDataset(cfg, Split.TRAIN, feature_dir=fdir, label_dir=ldir)
        assert len(ds) > 0
        loaded.append(ds.load_chunk(np.array([0, 2])))
    first = loaded[0]
    for other in loaded[1:]:
        for name in ("days", "start", "level", "aux", "y", "ts"):
            a, b = getattr(first, name), getattr(other, name)
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), name
        assert not np.array_equal(first.valid, other.valid)  # the sampler's, W-dependent


def test_a_day_s_rows_do_not_depend_on_the_other_days_of_the_chunk_or_the_threads(tmp_path):
    # a day's rows are its own: no mid_return or anything else across a day boundary of the
    # concatenated arrays, and the same with any chunk composition and on threads
    ds = dataset(tmp_path, chunk_days=4, price="bps", volume="log1p", aux=MODEL_AUX)

    def rows_of(data, k):
        i = data.days.tolist().index(k)
        lo, hi = data.start[i], data.start[i + 1]
        return [getattr(data, n)[lo:hi].tobytes() for n in ("level", "aux", "y", "ts", "valid")]

    alone = rows_of(ds.load_chunk(np.array([2])), 2)
    assert rows_of(ds.load_chunk(np.array([0, 2])), 2) == alone
    with ThreadPoolExecutor(3) as pool:
        assert rows_of(ds.load_chunk(np.array([1, 2, 3]), pool=pool), 2) == alone
