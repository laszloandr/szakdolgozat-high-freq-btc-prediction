"""Chunked training order with preloaded days (ADR 0005 A8; decision 29 as amended)."""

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


@pytest.mark.parametrize("aux", [(), MODEL_AUX])
def test_reading_from_a_loaded_chunk_equals_reading_from_the_memmaps(tmp_path, aux):
    ds = dataset(tmp_path, chunk_days=2, price="bps", volume="log1p", aux=aux)
    for chunk in ds.train_chunks(0):
        data = ds.load_chunk(chunk.days)
        assert set(data) == set(chunk.days.tolist())
        for cols in data.values():
            assert all(type(a) is np.ndarray for a in cols.values())  # in RAM, not memmaps
        d, r = chunk.day_idx[:13], chunk.rows[:13]
        a, b = ds.read(d, r, data=data), ds.read(d, r)
        for name in ("level", "aux", "y", "ts", "day"):
            x, y = getattr(a, name), getattr(b, name)
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), name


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
    with pytest.raises(ValueError, match="read-only"):
        data[0]["price"][0, 0] = 1


def test_a_day_file_replaced_after_the_index_was_built_is_refused(tmp_path):
    ds = dataset(tmp_path)
    path = ds.files(1)["ts"]
    np.save(path, np.load(path)[:-1])
    with pytest.raises(DatasetError, match="changed"):
        ds.load_chunk(np.array([1]))
