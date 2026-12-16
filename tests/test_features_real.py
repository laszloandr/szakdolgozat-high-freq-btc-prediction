"""Real stored days through the grid (slow; skipped when the store is absent)."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hft.config import load_config
from hft.features.grid import build_day
from hft.features.normalize import day_stats
from hft.features.stage import _arrays, _read_day, store_dir

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow

SPOT, PERP = "bybit-spot-btcusdt.yaml", "bybit-perp-btcusdt.yaml"
DAYS = [
    (SPOT, date(2026, 7, 31)),  # an ordinary 100 ms day
    (SPOT, date(2025, 6, 17)),  # the longest gap on spot (142.8 s) and 4 segments
    (PERP, date(2026, 5, 27)),  # 100 ms, a busy day
    (PERP, date(2025, 8, 21)),  # the archive changes its depth; the file starts at 02:14
    (PERP, date(2025, 10, 14)),  # a gap of 10.3 s
]


@pytest.mark.parametrize(("config", "day"), DAYS, ids=lambda v: str(v).removesuffix(".yaml"))
def test_real_day(config, day):
    cfg = load_config(REPO / "configs" / config)
    f, root = cfg.features, store_dir(cfg.run.data_root, cfg.features)
    path = root / f"{day:%Y-%m-%d}.parquet"
    if not path.is_file():
        pytest.skip(f"{path} absent")
    manifest = json.loads((root / "_manifest" / f"{day:%Y-%m-%d}.json").read_text())
    df = _read_day(path, f.depth)

    ts = df["ts"].cast(pl.Int64).to_numpy()
    assert (np.diff(ts) >= 0).all()
    seg = df["segment"].to_numpy()
    assert seg[0] == 0 and (np.diff(seg) >= 0).all()
    assert seg.max() + 1 == manifest["conversion"]["segments"]

    g = build_day(df, day, grid_ms=f.grid_ms, gap_max_ms=f.gap_max_ms, tick=f.tick, depth=f.depth)
    assert g.gaps == manifest["conversion"]["checks"]["gap"]["count"]
    assert g.rows == manifest["conversion"]["rows"]
    usable = g.block >= 0
    assert usable.mean() > 0.95
    assert (np.diff(g.ts_ns) == f.grid_ms * 1_000_000).all()
    assert (g.update_count[usable] >= 0).all() and np.isfinite(g.net_ofi[usable]).all()
    assert np.isfinite(g.net_ofi_deep[usable]).all() and np.isnan(g.net_ofi_deep[~usable]).all()
    raw = df.select(((pl.col("bid_0_price") + pl.col("ask_0_price")) / 2).alias("m"))["m"]
    as_of = np.searchsorted(ts, g.ts_ns // 1_000_000, side="right") - 1
    assert np.array_equal(g.mid(), raw.to_numpy()[as_of])  # the raw mid of the as-of row, exactly
    stats = day_stats(_arrays(g), g.scale)
    assert all(np.isfinite(m.std) and m.std > 0 for m in stats.values())
