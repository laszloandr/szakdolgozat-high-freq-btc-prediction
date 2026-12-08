"""Look-ahead guards for the feature pipeline (D1; data-contract.md checklist)."""

from datetime import date, timedelta

import numpy as np
import polars as pl
from book_factory import random_day

from hft.features.grid import build_day
from hft.features.normalize import day_stats, stats_for, zscore
from hft.features.represent import PRICE_REPRS, VOLUME_REPRS, level_block
from hft.features.stage import _arrays

D0 = date(2025, 5, 1)


def cache_of(df, day):
    return _arrays(build_day(df, day, grid_ms=200, gap_max_ms=2000, tick=0.1))


def normalised_day(caches, day, price_repr="raw"):
    by_day = {d: day_stats(c, 10) for d, c in caches.items()}  # every day, later ones included
    s = stats_for(day, by_day, k=5)
    c = caches[day]
    x = level_block(c["price"], c["size"], 10, price_repr, "raw")
    return zscore(x[:, 0::2], s[f"price:{price_repr}"], level=True)[0]  # price columns


def scaled(df, factor):
    prices = [c for c in df.columns if c.endswith("_price")]
    return df.with_columns([(pl.col(c) * factor).round(1) for c in prices])


def test_later_days_never_change_a_day_s_features():
    days = [D0 + timedelta(days=i) for i in range(8)]
    frames = {d: random_day(d, seconds=60, seed=i) for i, d in enumerate(days)}
    caches = {d: cache_of(f, d) for d, f in frames.items()}
    target = days[5]
    before = normalised_day(caches, target)
    for d in days[6:]:
        caches[d] = cache_of(scaled(frames[d], 10), d)
    after = normalised_day(caches, target)
    assert np.array_equal(before, after)


def test_rows_after_a_grid_point_never_change_its_values():
    df = random_day(D0, seconds=60, seed=3)
    base = cache_of(df, D0)
    cut_ms = int(df["ts"].cast(pl.Int64)[len(df) // 2])
    later = pl.col("ts").cast(pl.Int64) > cut_ms
    changed = df.with_columns(
        pl.when(later).then(pl.col("bid_0_size") * 3 + 1).otherwise(pl.col("bid_0_size")),
        pl.when(later).then(pl.lit(False)).otherwise(pl.col("valid")).alias("valid"),
    )
    other = cache_of(changed, D0)
    k = int(np.searchsorted(base["ts"] // 1_000_000, cut_ms, side="right"))  # points with g <= cut
    for name, arr in base.items():
        np.testing.assert_array_equal(arr[:k], other[name][:k], err_msg=name)


def test_every_representation_is_defined_on_every_usable_point():
    c = cache_of(random_day(D0, seconds=60, seed=5), D0)
    usable = c["block"] >= 0
    for p in PRICE_REPRS:
        for v in VOLUME_REPRS:
            x = level_block(c["price"], c["size"], 10, p, v)
            assert np.isfinite(x[usable]).all(), (p, v)


def test_a_later_arrival_time_can_only_make_a_point_unusable_never_change_a_value():
    # The gap rule looks at when the next row arrives (data-contract.md, "Gaps"). Delay every row
    # after row i by 3 s: points before the original arrival of row i+1 have the same information
    # in both versions. They may turn unusable (-1), but no usable value may change.
    df = random_day(D0, seconds=60, seed=4)
    ts = df["ts"].cast(pl.Int64).to_numpy()
    base = cache_of(df, D0)
    g_ms = base["ts"] // 1_000_000
    # a row i in the second half with a grid point strictly between it and row i+1
    i = next(
        j for j in range(len(ts) // 2, len(ts) - 1) if ((g_ms > ts[j]) & (g_ms < ts[j + 1])).any()
    )
    later = pl.col("ts").cast(pl.Int64) > int(ts[i])
    shifted = df.with_columns(
        pl.when(later)
        .then(pl.col("ts") + pl.duration(seconds=3))
        .otherwise(pl.col("ts"))
        .alias("ts")
    )
    other = cache_of(shifted, D0)
    k = int(np.searchsorted(g_ms, ts[i + 1], side="left"))  # points with g < original arrival
    b0, b1 = base["block"][:k], other["block"][:k]
    assert ((b1 == b0) | (b1 == -1)).all()
    assert (b1 == -1).sum() > (b0 == -1).sum()  # the delay did make a point unusable
    both = (b0 >= 0) & (b1 >= 0)
    for name, arr in base.items():
        np.testing.assert_array_equal(arr[:k][both], other[name][:k][both], err_msg=name)
