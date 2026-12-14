"""The windowed dataset on the real caches (slow; skipped when the caches of this configuration are
absent). Train days only."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from hft.config import DatasetConfig, load_config
from hft.datasets.bench import cache_dirs
from hft.datasets.splits import Split
from hft.datasets.windows import WindowDataset
from hft.features.normalize import zscore
from hft.features.represent import MODEL_AUX, aux_column, level_block
from hft.runner import RunnerError

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow

# the day with the longest gap (142.8 s) and 4 segments, and an ordinary 100 ms day
DAYS = [date(2025, 6, 17), date(2026, 7, 31)]


@pytest.fixture(scope="module")
def ds():
    cfg = load_config(REPO / "configs" / "bybit-spot-btcusdt.yaml")
    try:
        dirs = cache_dirs(cfg)
    except RunnerError as exc:
        pytest.skip(str(exc))
    spec = DatasetConfig.model_validate(
        cfg.dataset.model_dump() | {"price": "bps", "volume": "log1p", "aux": MODEL_AUX}
    )
    return WindowDataset(
        cfg, Split.TRAIN, feature_dir=dirs["features"], label_dir=dirs["labels"], spec=spec
    )


def test_floors_never_bind_on_train(ds):
    # ADR 0002 A18: a floor is half the smallest train rolling σ, so it cannot bind on train
    assert ds.floor_bound == {}


@pytest.mark.parametrize("day", DAYS, ids=str)
def test_valid_points_match_a_sliding_window_count(ds, day):
    k = ds.days.index(day)
    arrays = ds._day(k)
    block, y = np.asarray(arrays["block"]), np.asarray(arrays["y"])
    w = ds.window
    windows = np.lib.stride_tricks.sliding_window_view(block, w)  # rows j-w+1 … j
    same = (windows.min(axis=1) == windows.max(axis=1)) & (windows[:, -1] >= 0)
    j = np.arange(w - 1, len(block))
    expected = j[same & (y[j] != -1) & (j >= w)]
    d, r = ds.eval_points()
    assert np.array_equal(r[d == k], expected)


@pytest.mark.parametrize("day", DAYS, ids=str)
def test_batch_equals_a_direct_computation_on_a_real_day(ds, day):
    k = ds.days.index(day)
    d, r = ds.eval_points()
    rows = np.random.default_rng(0).choice(r[d == k], 64, replace=False)
    batch = ds.read(np.full(64, k, np.int32), rows)
    arrays = {c: np.asarray(v) for c, v in ds._day(k).items()}
    stats, spec, w = ds._stats[k], ds.spec, ds.window
    lb = level_block(arrays["price"], arrays["size"], ds.scale, spec.price, spec.volume)
    level = np.empty_like(lb)
    for start, key in ((0, "price"), (2, "price"), (1, "size"), (3, "size")):
        m = stats[f"{key}:{spec.price if key == 'price' else spec.volume}"]
        level[:, start::4] = zscore(lb[:, start::4], m, level=True)[0]
    for i, j in enumerate(rows):
        assert np.array_equal(batch.level[i], level[j - w + 1 : j + 1].astype(np.float32))
        assert batch.ts[i] == arrays["ts"][j] and batch.y[i] == arrays["y"][j]
    for c_i, c in enumerate(spec.aux):
        x = zscore(aux_column(arrays, c), stats[f"aux:{c}"], level=False, floor=spec.sigma_floor[c])
        for i, j in enumerate(rows):
            assert np.array_equal(batch.aux[i, :, c_i], x[0][j - w + 1 : j + 1].astype(np.float32))


def test_the_real_epoch_has_eight_even_chunks_holding_every_training_point(ds):
    # ADR 0005 A8: 452 train days in chunks of at most 64 days -> 4 x 57 and 4 x 56
    chunks = ds.train_chunks(0)
    assert len(ds.days) == 452
    assert sorted(len(c.days) for c in chunks) == [56] * 4 + [57] * 4
    assert sum(len(c.rows) for c in chunks) == len(ds.train_points(0, shuffle=False)[1])


def test_a_real_batch_from_a_loaded_chunk_equals_the_memmap_batch(ds):
    chunk = ds.train_chunks(0)[0]
    small = chunk.days[:2]  # two days are enough to compare; a whole chunk is about 5 GB
    keep = np.isin(chunk.day_idx, small)
    d, r = chunk.day_idx[keep][:1024], chunk.rows[keep][:1024]
    a, b = ds.read(d, r, data=ds.load_chunk(small)), ds.read(d, r)
    for name in ("level", "aux", "y", "ts", "day"):
        assert getattr(a, name).tobytes() == getattr(b, name).tobytes(), name


def test_a_real_five_minute_batch_from_a_loaded_chunk_equals_the_memmap_batch(ds):
    # ADR 0005 A10 at the candidate window W = 1500 (decision 20): bitwise the reference
    spec = DatasetConfig.model_validate(ds.spec.model_dump() | {"window": 1500})
    cfg = load_config(REPO / "configs" / "bybit-spot-btcusdt.yaml")
    long = WindowDataset(
        cfg, Split.TRAIN, feature_dir=ds.feature_dir, label_dir=ds.label_dir, spec=spec
    )
    chunk = long.train_chunks(0)[0]
    small = chunk.days[:3]
    keep = np.isin(chunk.day_idx, small)
    d, r = chunk.day_idx[keep][:256], chunk.rows[keep][:256]
    a, b = long.read(d, r, data=long.load_chunk(small)), long.read(d, r)
    assert a.level.shape == (256, 1500, 40)
    for name in ("level", "aux", "y", "ts", "day"):
        assert getattr(a, name).tobytes() == getattr(b, name).tobytes(), name
