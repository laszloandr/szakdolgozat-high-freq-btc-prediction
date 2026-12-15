"""The windowed dataset: valid decision points, sampling and per-batch reading (phase 5; D1, D3,
D4, D14; ADR 0003 A3, ADR 0005)."""

import json
from datetime import UTC, date, datetime

import numpy as np
import pytest
import window_factory as wf

from hft.datasets.splits import Split, TestSplitError
from hft.datasets.windows import Batch, DatasetError, WindowDataset
from hft.features.normalize import Moments, ZeroSigmaError, stats_for, zscore
from hft.features.represent import MODEL_AUX, aux_column, level_block

ALL_AUX = MODEL_AUX


def dataset(tmp_path, split=Split.TRAIN, layout=None, mutate=None, horizon_s=1.0, **kw):
    fdir, ldir = wf.write_caches(tmp_path, layout, horizon_s=horizon_s, mutate=mutate)
    cfg = wf.config(tmp_path, horizon_s=horizon_s, **kw)
    return WindowDataset(cfg, split, feature_dir=fdir, label_dir=ldir)


def load(ds, day):
    d = ds.feature_dir / f"date={day:%Y-%m-%d}"
    return {c: np.load(d / f"{c}.npy") for c in wf.COLUMNS}


def labels_of(ds, day):
    return np.load(ds.label_dir / f"date={day:%Y-%m-%d}" / "y.npy")


def brute_force(block, y, window):
    """Valid decision points counted directly from the mask, one row at a time."""
    out = []
    for j in range(len(block)):
        lo = j - window + 1
        if lo < 1 or block[j] < 0 or y[j] < 0:
            continue
        w = block[lo : j + 1]
        if (w == block[j]).all():
            out.append(j)
    return np.array(out, dtype=np.int64)


def as_set(points):
    d, r = points
    return set(zip(d.tolist(), r.tolist(), strict=True))


# --- valid decision points (D3) -------------------------------------------------------------


def holes_and_segments(day):
    # 600 points: a 30 s hole (150 points) at 200-350 and a segment change at 450
    return 600, wf.block_ids(600, holes=[(200, 350)], starts=[450])


def test_no_window_or_horizon_covers_a_hole_or_a_segment_change(tmp_path):
    ds = dataset(tmp_path, layout=holes_and_segments, window=20, horizon_s=2.0)
    day_idx, rows = ds.eval_points()
    assert len(rows) > 0
    steps = 10
    for k, j in zip(day_idx, rows, strict=True):
        block = load(ds, ds.days[k])["block"]
        window = block[j - 19 : j + 1]
        horizon = block[j : j + steps + 1]
        assert (window == block[j]).all() and block[j] >= 0
        assert (horizon == block[j]).all()
    # nothing spans the hole or the segment boundary
    assert not any(j - 19 < 350 and j + steps >= 200 for j in rows)
    assert not any(j - 19 <= 450 <= j + steps for j in rows)


def test_a_block_id_that_reappears_after_an_unusable_point_is_not_continuous(tmp_path):
    def layout(day):
        b = np.full(100, 0, np.int32)
        b[0] = -1
        b[50] = -1  # same id on both sides
        return 100, b

    ds = dataset(tmp_path, layout=layout, window=10)
    _, rows = ds.eval_points()
    assert not any(j - 9 <= 50 <= j for j in rows)


def test_dataset_length_equals_an_independent_count_from_the_mask(tmp_path):
    ds = dataset(tmp_path, layout=holes_and_segments, window=20, horizon_s=2.0)
    total = 0
    for k, day in enumerate(ds.days):
        expected = brute_force(load(ds, day)["block"], labels_of(ds, day), 20)
        d, r = ds.eval_points()
        assert np.array_equal(r[d == k], expected)
        total += len(expected)
    assert len(ds) == total


def test_every_window_has_strictly_increasing_timestamps_one_grid_step_apart(tmp_path):
    ds = dataset(tmp_path, layout=holes_and_segments, window=20, horizon_s=2.0)
    d, r = ds.eval_points()
    for k, j in zip(d[::7], r[::7], strict=True):
        ts = load(ds, ds.days[k])["ts"][j - 19 : j + 1]
        assert (np.diff(ts) == wf.GRID_NS).all()


def test_no_train_window_or_horizon_reaches_the_embargo(tmp_path):
    # D4: train ends 2025-05-09; the embargo day 2025-05-10 and later are never touched
    ds = dataset(tmp_path, window=20, horizon_s=2.0)
    d, r = ds.train_points(epoch=0, shuffle=False)
    first_ts = np.array([load(ds, day)["ts"][0] for day in ds.days])
    end = datetime(2025, 5, 10, tzinfo=UTC).timestamp() * 1e9
    start = datetime(2025, 5, 6, tzinfo=UTC).timestamp() * 1e9
    window_start = first_ts[d] + (r - 20) * wf.GRID_NS  # the row before the window included
    horizon_end = first_ts[d] + (r + 10) * wf.GRID_NS
    assert (window_start >= start).all() and (horizon_end < end).all()
    # the real guarantee (decision 6): every window and horizon lies inside its own day
    days_ns = np.array([datetime(x.year, x.month, x.day, tzinfo=UTC).timestamp() for x in ds.days])
    day_start = days_ns[d] * 1e9
    assert (window_start >= day_start).all() and (horizon_end < day_start + 86_400e9).all()


# --- splits and the test guard (D4) ---------------------------------------------------------


def test_test_split_needs_allow_test(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path)
    cfg = wf.config(tmp_path)
    with pytest.raises(TestSplitError):
        WindowDataset(cfg, Split.TEST, feature_dir=fdir, label_dir=ldir)
    ds = WindowDataset(cfg, Split.TEST, feature_dir=fdir, label_dir=ldir, allow_test=True)
    assert ds.days == [date(2025, 5, 13), date(2025, 5, 14)]


def test_warm_up_split_has_no_samples(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path)
    with pytest.raises(DatasetError, match="warm-up"):
        WindowDataset(wf.config(tmp_path), Split.WARMUP, feature_dir=fdir, label_dir=ldir)


def test_only_the_split_s_days_are_read(tmp_path):
    ds = dataset(tmp_path, split=Split.VAL)
    assert ds.days == [date(2025, 5, 11)]
    d, _ = ds.eval_points()
    assert set(d.tolist()) == {0}


# --- sampling (decision 19, ADR 0003 A3, ADR 0005 A2) ---------------------------------------


def test_a_cycle_of_stride_epochs_uses_every_valid_point_exactly_once(tmp_path):
    ds = dataset(tmp_path, layout=holes_and_segments, window=20, horizon_s=2.0)
    for cycle in range(3):
        seen = []
        for epoch in range(5 * cycle, 5 * cycle + 5):
            seen += list(zip(*(a.tolist() for a in ds.train_points(epoch)), strict=True))
        assert len(seen) == len(set(seen)) == len(ds)
        assert set(seen) == as_set(ds.eval_points())
        offsets = [ds.train_offset(e) for e in range(5 * cycle, 5 * cycle + 5)]
        assert sorted(offsets) == [0, 1, 2, 3, 4]


def test_the_offset_selects_points_by_grid_position_since_midnight(tmp_path):
    ds = dataset(tmp_path, window=20)
    for epoch in range(5):
        d, r = ds.train_points(epoch)
        ts = np.array([load(ds, ds.days[k])["ts"][j] for k, j in zip(d, r, strict=True)])
        assert ((ts // wf.GRID_NS) % 5 == ds.train_offset(epoch)).all()


def test_sampling_is_reproducible_from_the_seed_and_the_epoch(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path)

    def points(seed, epoch):
        ds = WindowDataset(
            wf.config(tmp_path, seed=seed), Split.TRAIN, feature_dir=fdir, label_dir=ldir
        )
        return ds.train_points(epoch), [ds.train_offset(e) for e in range(15)]

    (a, oa), (b, ob) = points(0, 3), points(0, 3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and oa == ob
    (c, oc) = points(7, 3)
    assert oc != oa or not np.array_equal(a[1], c[1])
    other_epoch, _ = points(0, 8)
    assert not np.array_equal(a[1], other_epoch[1])


def test_sequential_and_shuffled_order_use_the_same_points(tmp_path):
    ds = dataset(tmp_path, window=20)
    seq = ds.train_points(epoch=0, shuffle=False)
    shuf = ds.train_points(epoch=0, shuffle=True)
    assert as_set(seq) == as_set(shuf)
    key = seq[0].astype(np.int64) * 10**9 + seq[1]
    assert (np.diff(key) > 0).all()  # sequential: day, then row, ascending
    assert not np.array_equal(seq[1], shuf[1])


def test_evaluation_uses_every_valid_point_in_time_order(tmp_path):
    ds = dataset(tmp_path, split=Split.VAL, window=20)
    d, r = ds.eval_points()
    assert len(r) == len(ds)
    assert (np.diff(r) > 0).all()


# --- reading: representation and z-score per batch (decision 23, D1) -----------------------


def direct(ds, day, rows, price, volume, aux):
    """The whole day transformed and z-scored at once, then sliced: the reference."""
    cache = load(ds, day)
    by_day = {}
    for k in range(1, 6):
        d = date.fromordinal(day.toordinal() - k)
        raw = json.loads((ds.feature_dir / "stats" / f"{d:%Y-%m-%d}.json").read_text())
        by_day[d] = {key: Moments.from_dict(v) for key, v in raw.items()}
    stats = stats_for(day, by_day, 5)
    lb = level_block(cache["price"], cache["size"], wf.SCALE, price, volume)
    out = np.empty_like(lb)
    out[:, 0::4] = zscore(lb[:, 0::4], stats[f"price:{price}"], level=True)[0]
    out[:, 2::4] = zscore(lb[:, 2::4], stats[f"price:{price}"], level=True)[0]
    out[:, 1::4] = zscore(lb[:, 1::4], stats[f"size:{volume}"], level=True)[0]
    out[:, 3::4] = zscore(lb[:, 3::4], stats[f"size:{volume}"], level=True)[0]
    a = (
        np.stack(
            [
                zscore(aux_column(cache, c), stats[f"aux:{c}"], level=False, floor=wf.FLOORS[c])[0]
                for c in aux
            ],
            axis=-1,
        )
        if aux
        else np.empty((len(lb), 0))
    )
    w = ds.window
    level = np.stack([out[j - w + 1 : j + 1] for j in rows]).astype(np.float32)
    auxb = np.stack([a[j - w + 1 : j + 1] for j in rows]).astype(np.float32)
    return level, auxb


@pytest.mark.parametrize("price", ["raw", "ticks", "bps"])
@pytest.mark.parametrize("volume", ["raw", "log1p"])
def test_batch_equals_a_direct_computation_on_the_whole_day(tmp_path, price, volume):
    ds = dataset(
        tmp_path,
        layout=holes_and_segments,
        window=20,
        horizon_s=2.0,
        price=price,
        volume=volume,
        aux=ALL_AUX,
    )
    d, r = ds.eval_points()
    pick = np.random.default_rng(0).choice(len(r), 40, replace=False)
    batch = ds.read(d[pick], r[pick])
    for k in np.unique(d[pick]):
        sel = d[pick] == k
        level, auxb = direct(ds, ds.days[k], r[pick][sel], price, volume, ALL_AUX)
        assert np.array_equal(batch.level[sel], level)
        assert np.array_equal(batch.aux[sel], auxb)


def test_batch_shapes_dtypes_and_order(tmp_path):
    ds = dataset(tmp_path, window=20, aux=("obi_l1", "net_ofi"))
    d, r = ds.eval_points()
    pick = np.random.default_rng(1).permutation(len(r))[:16]
    batch = ds.read(d[pick], r[pick])
    assert isinstance(batch, Batch)
    assert batch.level.shape == (16, 20, 40) and batch.level.dtype == np.float32
    assert batch.aux.shape == (16, 20, 2) and batch.aux.dtype == np.float32
    assert batch.y.dtype == np.int64 and batch.ts.dtype == np.int64
    for i, (k, j) in enumerate(zip(d[pick], r[pick], strict=True)):
        # D14: the decision time is the timestamp of the window's last row, carried per sample
        assert batch.ts[i] == load(ds, ds.days[k])["ts"][j]
        assert batch.y[i] == labels_of(ds, ds.days[k])[j]
        assert batch.day[i] == k
    assert np.isfinite(batch.level).all() and np.isfinite(batch.aux).all()


def test_without_aux_the_aux_block_is_empty(tmp_path):
    ds = dataset(tmp_path, window=20)
    d, r = ds.eval_points()
    assert ds.read(d[:3], r[:3]).aux.shape == (3, 20, 0)


@pytest.mark.parametrize("window", [100, 1500])
def test_the_paper_window_and_the_five_minute_window_both_work(tmp_path, window):
    ds = dataset(tmp_path, layout=plain_long, window=window, aux=("mid_return",))
    d, r = ds.eval_points()
    assert r.min() >= window
    batch = ds.read(d[:4], r[:4])
    assert batch.level.shape == (4, window, 40) and batch.aux.shape == (4, window, 1)


def plain_long(day):
    return 1700, wf.block_ids(1700)


def test_rows_after_the_decision_point_and_later_days_never_change_a_sample(tmp_path):
    day, j = date(2025, 5, 7), 150
    base = dataset(tmp_path / "a", window=20, price="ticks", volume="log1p", aux=ALL_AUX)

    def perturb(d, arrays):
        if d > day:
            arrays["price"][:] += 1000
            arrays["size"][:] *= 3
        if d == day:
            arrays["price"][j + 1 :] += 1000
            arrays["size"][j + 1 :] *= 3
            for c in ("net_ofi", "absolute_ofi_sum", "net_ofi_deep"):
                arrays[c][j + 1 :] *= 5

    changed = dataset(
        tmp_path / "b", window=20, price="ticks", volume="log1p", aux=ALL_AUX, mutate=perturb
    )
    k = base.days.index(day)
    a = base.read(np.array([k]), np.array([j]))
    b = changed.read(np.array([k]), np.array([j]))
    assert np.array_equal(a.level, b.level) and np.array_equal(a.aux, b.aux)
    assert a.ts[0] == b.ts[0]


def test_a_binding_floor_is_recorded_per_day_and_scales_the_column(tmp_path):
    def constant_ofi(d, arrays):
        usable = arrays["block"] >= 0
        arrays["net_ofi"][usable] = 0.5

    ds = dataset(tmp_path, window=20, aux=("net_ofi",), mutate=constant_ofi)
    assert ds.floor_bound == {f"{d:%Y-%m-%d}": ["net_ofi"] for d in ds.days}
    d, r = ds.eval_points()
    assert (ds.read(d[:5], r[:5]).aux == 0).all()
    other = dataset(tmp_path / "x", window=20, aux=("obi_l1",), mutate=constant_ofi)
    assert other.floor_bound == {}


def test_a_zero_level_sigma_fails_when_the_dataset_is_built(tmp_path):
    def flat_sizes(d, arrays):
        arrays["size"][:] = 1.0

    with pytest.raises(ZeroSigmaError):
        dataset(tmp_path, window=20, mutate=flat_sizes)


# --- alignment of the label cache with the feature cache (D14) -----------------------------


@pytest.mark.parametrize("field", ["points", "first_ts_ns", "features_key"])
def test_a_label_cache_that_does_not_match_the_feature_cache_is_refused(tmp_path, field):
    fdir, ldir = wf.write_caches(tmp_path)
    if field == "features_key":
        (ldir / "_stage.json").write_text(json.dumps({"inputs": {"features": "other"}}))
    else:
        meta = json.loads((ldir / "meta.json").read_text())
        meta["days"]["2025-05-07"][field] += 1
        (ldir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(DatasetError):
        WindowDataset(wf.config(tmp_path), Split.TRAIN, feature_dir=fdir, label_dir=ldir)


def test_a_label_cache_with_another_grid_is_refused(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path)
    meta = json.loads((ldir / "meta.json").read_text())
    meta["grid_ms"] = 100
    (ldir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(DatasetError, match="grid"):
        WindowDataset(wf.config(tmp_path), Split.TRAIN, feature_dir=fdir, label_dir=ldir)


# --- review findings 2026-12-13 (validity review of phase 5) --------------------------------


@pytest.mark.parametrize(
    "row, why",
    [
        (360, "window covers the end of the hole"),
        (455, "window covers the segment start"),
        (150, "window ends before the hole but its horizon crosses it"),
    ],
)
def test_reading_a_row_that_is_not_a_valid_decision_point_raises(tmp_path, row, why):
    # D3: read() must not serve a window or horizon across a hole or a segment change, even when
    # the caller builds its own rows (backtest, evaluation loops)
    ds = dataset(tmp_path, layout=holes_and_segments, window=20, horizon_s=60.0)
    with pytest.raises(DatasetError, match="not a valid decision point"):
        ds.read(np.array([0]), np.array([row]))


def test_reading_across_a_reused_block_id_raises(tmp_path):
    def layout(day):
        b = np.full(100, 0, np.int32)
        b[0] = -1
        b[50] = -1
        return 100, b

    ds = dataset(tmp_path, layout=layout, window=10)
    with pytest.raises(DatasetError, match="not a valid decision point"):
        ds.read(np.array([0]), np.array([55]))


def test_offset_counts_grid_positions_from_midnight_for_any_stride(tmp_path):
    # with stride 7, 432,000 grid points a day are not a multiple of the stride, so a position
    # counted from 1970 would differ from one counted from midnight
    ds = dataset(tmp_path, window=20, stride=7)
    for epoch in range(7):
        d, r = ds.train_points(epoch)
        for k, j in zip(d[:50], r[:50], strict=True):
            ts = int(load(ds, ds.days[k])["ts"][j])
            assert (ts % (86_400 * 10**9)) // wf.GRID_NS % 7 == ds.train_offset(epoch)


def test_a_label_cache_with_another_horizon_or_threshold_is_refused(tmp_path):
    fdir, ldir = wf.write_caches(tmp_path, horizon_s=1.0)
    with pytest.raises(DatasetError, match="horizon"):
        WindowDataset(
            wf.config(tmp_path, horizon_s=2.0), Split.TRAIN, feature_dir=fdir, label_dir=ldir
        )


def test_one_value_computed_by_hand(tmp_path):
    # independent of Moments, stats_for, zscore and level_block: the ticks of ask_0 and obi_l1
    # z-scored with the mean and σ of the five previous days, computed directly with numpy
    ds = dataset(tmp_path, window=20, price="ticks", aux=("obi_l1",))
    day = date(2025, 5, 8)
    k = ds.days.index(day)
    d, r = ds.eval_points()
    j = int(r[d == k][10])
    ticks, obi = [], []
    for i in range(1, 6):
        prev = load(ds, date.fromordinal(day.toordinal() - i))
        u = prev["block"] >= 0
        p = prev["price"][u].astype(np.float64)
        mid2 = p[:, 0] + p[:, 1]
        ticks.append((2 * p - mid2[:, None]) / 2)
        s = prev["size"][u].astype(np.float64)
        obi.append((s[:, 1] - s[:, 0]) / (s[:, 1] + s[:, 0]))
    ticks, obi = np.concatenate(ticks).ravel(), np.concatenate(obi)
    cur = load(ds, day)
    p, s = cur["price"][j].astype(np.float64), cur["size"][j].astype(np.float64)
    ask0_ticks = (2 * p[0] - (p[0] + p[1])) / 2
    obi_j = (s[1] - s[0]) / (s[1] + s[0])
    batch = ds.read(np.array([k]), np.array([j]))
    assert batch.level[0, -1, 0] == pytest.approx((ask0_ticks - ticks.mean()) / ticks.std(), 1e-5)
    floor = wf.FLOORS["obi_l1"]
    expected = (obi_j - obi.mean()) / max(obi.std(), floor)
    assert batch.aux[0, -1, 0] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("day_idx", [-1, 4])
def test_a_day_index_outside_the_split_is_refused(tmp_path, day_idx):
    ds = dataset(tmp_path, window=20)  # train: 4 days
    d, r = ds.eval_points()
    with pytest.raises(DatasetError, match="day index"):
        ds.read(np.array([day_idx]), r[:1])


@pytest.mark.parametrize("missing", ["labels", "splits", "features"])
def test_a_missing_section_is_a_dataset_error(tmp_path, missing):
    fdir, ldir = wf.write_caches(tmp_path)
    cfg = wf.config(tmp_path)
    spec = cfg.dataset
    bare = cfg.model_construct(**(dict(cfg) | {missing: None, "dataset": None}))
    with pytest.raises(DatasetError, match=missing):
        WindowDataset(bare, Split.TRAIN, feature_dir=fdir, label_dir=ldir, spec=spec)
