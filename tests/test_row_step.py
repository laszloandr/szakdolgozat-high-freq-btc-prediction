"""Row step, common history, unlabelled decision points and point states (ADR 0006 A2, B1–B4)."""

from datetime import date

import numpy as np
import pytest
import window_factory as wf
from pydantic import ValidationError

from hft.config import Config, DatasetConfig
from hft.datasets.producer import produce
from hft.datasets.splits import Split
from hft.datasets.windows import DatasetError, WindowDataset

HISTORY = 90  # rows every variant needs behind its decision point
VARIANTS = {"A": (30, 1), "B": (3, 10), "C": (90, 1), "D": (9, 10)}  # the 2 x 2 design in small


def holes(day):
    return 600, wf.block_ids(600, holes=[(200, 260)], starts=[430])


def caches(tmp_path, layout=holes, **kw):
    return wf.write_caches(tmp_path, layout, horizon_s=2.0, **kw)


def dataset(tmp_path, dirs, window, step, *, history=HISTORY, split=Split.TRAIN, **kw):
    cfg = wf.config(tmp_path, horizon_s=2.0)
    spec = DatasetConfig.model_validate(
        cfg.dataset.model_dump() | {"window": window, "row_step": step, "history_rows": history}
    )
    return WindowDataset(cfg, split, feature_dir=dirs[0], label_dir=dirs[1], spec=spec, **kw)


def column(ds, k, name):
    return np.load(ds.feature_dir / f"date={ds.days[k]:%Y-%m-%d}" / f"{name}.npy")


# --- configuration ------------------------------------------------------------------------------


def test_the_defaults_are_every_row_and_no_extra_history():
    d = wf.config(wf.Path("/tmp/x")).dataset
    assert d.row_step == 1 and d.history_rows is None
    assert d.span == d.history == d.window


def test_a_history_shorter_than_the_window_s_span_is_refused():
    base = wf.config(wf.Path("/tmp/x")).dataset.model_dump()
    DatasetConfig.model_validate(base | {"window": 9, "row_step": 10, "history_rows": 81})
    with pytest.raises(ValidationError, match="history_rows"):
        DatasetConfig.model_validate(base | {"window": 9, "row_step": 10, "history_rows": 80})


def test_aux_columns_need_every_row():
    # they hold changes per 200 ms: between two rows 3 s apart they would have to be summed
    base = wf.config(wf.Path("/tmp/x")).dataset.model_dump()
    with pytest.raises(ValidationError, match="row_step"):
        DatasetConfig.model_validate(base | {"row_step": 15, "aux": ("mid_return",)})


def test_the_embargo_check_counts_the_history(tmp_path):
    cfg = wf.config(tmp_path)
    data = cfg.model_dump()
    data["dataset"]["history_rows"] = 86_400 * 5
    with pytest.raises(ValidationError, match="embargo"):
        Config.model_validate(data)


# --- the same decision points and the same rows for every variant -------------------------------


def test_every_variant_has_the_same_decision_points_and_training_order(tmp_path):
    dirs = caches(tmp_path)
    sets = [dataset(tmp_path, dirs, w, s) for w, s in VARIANTS.values()]
    first = sets[0]
    assert len(first) > 0
    for ds in sets[1:]:
        for a, b in zip(first.eval_points(), ds.eval_points(), strict=True):
            assert np.array_equal(a, b)
        for epoch in (0, 3):
            for x, y in zip(first.train_chunks(epoch), ds.train_chunks(epoch), strict=True):
                assert np.array_equal(x.rows, y.rows) and np.array_equal(x.day_idx, y.day_idx)


def test_the_history_lies_in_one_continuous_run(tmp_path):
    ds = dataset(tmp_path, caches(tmp_path), *VARIANTS["B"])
    d, r = ds.eval_points()
    for k, j in zip(d, r, strict=True):
        b = column(ds, k, "block")[j - HISTORY + 1 : j + 1]
        assert (b == b[-1]).all() and b[-1] >= 0


def test_the_variants_read_the_same_rows_of_the_same_history(tmp_path):
    dirs = caches(tmp_path)
    sets = {n: dataset(tmp_path, dirs, w, s) for n, (w, s) in VARIANTS.items()}
    d, r = sets["C"].eval_points()
    pick = np.random.default_rng(0).choice(len(r), 25, replace=False)
    batch = {n: ds.read(d[pick], r[pick]) for n, ds in sets.items()}
    c = batch["C"].level
    assert np.array_equal(batch["A"].level, c[:, -30:])
    assert np.array_equal(batch["D"].level, c[:, -81::10])  # snapshots, not averages
    assert np.array_equal(batch["B"].level, c[:, -21::10])
    for n in "ABD":
        assert np.array_equal(batch[n].y, batch["C"].y)
        assert np.array_equal(batch[n].ts, batch["C"].ts)


@pytest.mark.parametrize("name", VARIANTS)
def test_both_reading_paths_give_the_same_samples(tmp_path, name):
    ds = dataset(tmp_path, caches(tmp_path), *VARIANTS[name])
    chunk = ds.train_chunks(0)[0]
    data = ds.load_chunk(chunk.days)
    a = ds.read(chunk.day_idx, chunk.rows)
    b = ds.read(chunk.day_idx, chunk.rows, data=data)
    for x, y in ((a.level, b.level), (a.aux, b.aux), (a.y, b.y), (a.ts, b.ts)):
        assert np.array_equal(x, y)


def test_the_first_possible_point_reads_no_row_before_the_day(tmp_path):
    # history = span: the first decision point of a day is row `span`
    ds = dataset(tmp_path, caches(tmp_path, wf.plain()), 9, 10, history=None)
    d, r = ds.eval_points()
    assert r.min() == 81
    assert np.isfinite(ds.read(d[:1], r[:1]).level).all()


def test_rows_after_the_decision_point_never_change_a_sample(tmp_path):
    day, j = date(2025, 5, 7), 150

    def future(d, arrays):
        if d == day:
            arrays["size"][j + 1 :] *= 3

    a = dataset(tmp_path / "a", caches(tmp_path / "a", wf.plain()), *VARIANTS["D"])
    b = dataset(tmp_path / "b", caches(tmp_path / "b", wf.plain(), mutate=future), *VARIANTS["D"])
    k = a.days.index(day)
    assert np.array_equal(a.read([k], [j]).level, b.read([k], [j]).level)


# --- decision points without a label (D20) ------------------------------------------------------


def test_unlabelled_points_are_served_only_on_request_and_never_for_training(tmp_path):
    dirs = caches(tmp_path)
    labelled = dataset(tmp_path, dirs, 30, 1, split=Split.VAL)
    every = dataset(tmp_path, dirs, 30, 1, split=Split.VAL, labelled=False)
    a, b = (set(x.eval_points()[1].tolist()) for x in (labelled, every))
    assert a < b
    d, r = every.eval_points()
    data = every.load_chunk(np.array([0]))
    y = every.read(d, r, data=data).y
    assert set(r[y == -1].tolist()) == b - a
    assert np.array_equal(every.read(d, r).y, y)
    with pytest.raises(DatasetError, match="decision point"):
        labelled.read([0], [min(b - a)])
    with pytest.raises(DatasetError, match="label"):
        dataset(tmp_path, dirs, 30, 1, split=Split.TRAIN, labelled=False)


# --- evaluation points and chunks ---------------------------------------------------------------


def test_sparse_evaluation_points_are_fixed_grid_positions_in_time_order(tmp_path):
    ds = dataset(tmp_path, caches(tmp_path), 30, 1, split=Split.VAL)
    d, r = ds.eval_points(stride=10)
    ts = column(ds, 0, "ts")[r]
    assert len(r) and ((ts // wf.GRID_NS) % 10 == 0).all() and (np.diff(ts) > 0).all()
    assert set(r.tolist()) < set(ds.eval_points()[1].tolist())
    dense = set(ds.eval_points(stride=5)[1].tolist())
    assert set(r.tolist()) < dense  # a multiple of the dense stride is a subset of it
    with pytest.raises(ValueError, match="stride"):
        ds.eval_points(stride=0)


def test_evaluation_chunks_keep_the_points_in_order(tmp_path):
    ds = dataset(tmp_path, caches(tmp_path), 30, 1)  # four days, chunks of at most two
    points = ds.eval_points(stride=7)
    chunks = ds.consecutive_chunks(points)
    assert [c.days.tolist() for c in chunks] == [[0, 1], [2, 3]]
    got = list(produce(ds, chunks, 16, threads=2, queue_depth=3))
    want = ds.read(*points)
    assert np.array_equal(np.concatenate([b.ts for b in got]), want.ts)
    assert np.array_equal(np.concatenate([b.level for b in got]), want.level)


# --- states and outcomes ------------------------------------------------------------------------


def test_state_and_outcome_equal_a_row_by_row_count(tmp_path):
    ds = dataset(tmp_path, caches(tmp_path), 5, 1, history=None)
    h = 10
    d, r = ds.eval_points()
    s, o = ds.state(d, r), ds.outcome(d, r)
    missing = 0
    for i, (k, j) in enumerate(zip(d, r, strict=True)):
        price, block = column(ds, k, "price"), column(ds, k, "block")
        mid2 = price[:, 0].astype(int) + price[:, 1]
        size = column(ds, k, "size")[j].astype(float)
        assert s.mid2[i] == mid2[j] and s.ts[i] == column(ds, k, "ts")[j]
        assert s.obi_l1[i] == pytest.approx((size[1] - size[0]) / (size[1] + size[0]))
        assert s.block[i] == block[j]
        assert o.exists[i] and o.change[i] == mid2[j + h] - mid2[j]
        assert o.y[i] == np.sign(o.change[i]) * (abs(o.change[i]) * 1e4 > mid2[j]) + 1
        past = j >= h and (block[j - h : j + 1] == block[j]).all()
        assert s.has_past[i] == past
        if past:
            assert s.past_change[i] == mid2[j] - mid2[j - h] and s.past_mid2[i] == mid2[j - h]
        missing += not past
    assert missing > 0


def test_the_state_never_depends_on_later_rows(tmp_path):
    day, j = date(2025, 5, 7), 150

    def future(d, arrays):
        if d == day:
            arrays["price"][j + 1 :] += 50
            arrays["size"][j + 1 :] *= 2

    a = dataset(tmp_path / "a", caches(tmp_path / "a", wf.plain()), 5, 1)
    b = dataset(tmp_path / "b", caches(tmp_path / "b", wf.plain(), mutate=future), 5, 1)
    k = a.days.index(day)
    x, y = a.state([k], [j]), b.state([k], [j])
    for f in ("mid2", "past_change", "past_mid2", "has_past", "obi_l1", "block"):
        assert np.array_equal(getattr(x, f), getattr(y, f))


def test_class_counts_cover_every_labelled_point(tmp_path):
    ds = dataset(tmp_path, caches(tmp_path), 30, 1)
    y = ds.read(*ds.eval_points()).y
    assert ds.class_counts().tolist() == np.bincount(y, minlength=3).tolist()
