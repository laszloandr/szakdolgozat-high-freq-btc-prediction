"""Per-day statistics, causal merge and z-score (hft.features.normalize; D1, decisions 14–15)."""

from datetime import date, timedelta

import numpy as np
import pytest

from hft.features.normalize import (
    STAT_KEYS,
    MissingStatsError,
    Moments,
    ZeroSigmaError,
    day_stats,
    stats_for,
    zscore,
)

D0 = date(2025, 5, 1)


def moments(x):
    x = np.asarray(x, float)
    return Moments.of(x)


def test_moments_of_values():
    m = moments([1.0, 2.0, 3.0, 4.0])
    assert m.count == 4 and m.mean == 2.5 and m.m2 == pytest.approx(5.0)
    assert m.std == pytest.approx(np.std([1, 2, 3, 4]))


def test_chan_merge_equals_direct_computation_near_1e5():
    rng = np.random.default_rng(0)
    parts = [100_000 + rng.normal(0, 0.05, size=rng.integers(1_000, 5_000)) for _ in range(7)]
    merged = Moments.merge_all([moments(p) for p in parts])
    direct = np.concatenate(parts)
    assert merged.count == len(direct)
    assert merged.mean == pytest.approx(direct.mean(), rel=1e-15)
    assert merged.std == pytest.approx(direct.std(), rel=1e-9)


def test_round_trip_through_json_dict():
    m = moments([1.0, 5.0, 9.0])
    assert Moments.from_dict(m.to_dict()) == m


def stats_by_day(n, value=1.0):
    return {
        D0 + timedelta(days=i): {k: moments([value, value + i + 1.0]) for k in STAT_KEYS}
        for i in range(n)
    }


def test_stats_for_uses_exactly_the_k_previous_days():
    by_day = stats_by_day(7)
    d = D0 + timedelta(days=6)
    got = stats_for(d, by_day, k=5)
    expected = Moments.merge_all([by_day[D0 + timedelta(days=i)]["price:raw"] for i in range(1, 6)])
    assert got["price:raw"] == expected


def test_stats_for_never_reads_the_day_itself_or_later_days():
    by_day = stats_by_day(8)
    d = D0 + timedelta(days=6)
    before = stats_for(d, by_day, k=5)
    by_day[d] = {k: moments([1e9, -1e9]) for k in STAT_KEYS}
    by_day[d + timedelta(days=1)] = {k: moments([7e9, 3.0]) for k in STAT_KEYS}
    assert stats_for(d, by_day, k=5) == before


def test_warm_up_day_has_no_statistics():
    by_day = stats_by_day(5)
    with pytest.raises(MissingStatsError):
        stats_for(D0 + timedelta(days=4), by_day, k=5)


def test_missing_previous_day_raises():
    by_day = stats_by_day(7)
    del by_day[D0 + timedelta(days=3)]
    with pytest.raises(MissingStatsError):
        stats_for(D0 + timedelta(days=6), by_day, k=5)


def test_level_block_zero_sigma_fails():
    with pytest.raises(ZeroSigmaError):
        zscore(np.array([1.0, 1.0]), moments([3.0, 3.0]), level=True)


def test_level_block_non_finite_sigma_fails():
    with pytest.raises(ZeroSigmaError):
        zscore(np.array([1.0]), Moments(count=2, mean=0.0, m2=float("nan")), level=True)


def test_level_block_has_no_floor():
    with pytest.raises(ValueError):
        zscore(np.array([1.0]), moments([1.0, 3.0]), level=True, floor=0.5)


def test_aux_floor_binds_and_is_reported():
    z, bound = zscore(np.array([2.0]), moments([1.0, 1.0]), level=False, floor=0.5)
    assert bound and z[0] == pytest.approx(2.0)


def test_aux_floor_not_binding():
    z, bound = zscore(np.array([3.0]), moments([1.0, 3.0]), level=False, floor=0.1)
    assert not bound and z[0] == pytest.approx(1.0)


def test_aux_needs_a_floor():
    with pytest.raises(ValueError):
        zscore(np.array([1.0]), moments([1.0, 3.0]), level=False)


def test_day_stats_pool_per_kind_over_usable_points_only():
    # point 0: first of its block (-1); points 1, 2 usable; point 3 unusable
    price = np.array(
        [[600_001, 600_000], [600_001, 600_000], [600_003, 600_002], [999_999, 1]], np.int32
    )
    size = np.array([[9.0, 9.0], [1.0, 2.0], [3.0, 4.0], [100.0, 100.0]], np.float32)
    cache = {
        "price": price,
        "size": size,
        "block": np.array([-1, 0, 0, -1], np.int32),
        "net_ofi": np.array([np.nan, 0.0, 1.0, np.nan], np.float32),
        "absolute_ofi_sum": np.array([np.nan, 0.0, 1.0, np.nan], np.float32),
        "net_ofi_deep": np.array([np.nan, 0.0, 2.0, np.nan], np.float32),
        "update_count": np.array([-1, 0, 1, -1], np.int32),
        "book_age_ms": np.array([-1, 10, 20, -1], np.int32),
    }
    s = day_stats(cache, scale=10)
    assert set(s) == set(STAT_KEYS)
    assert s["price:raw"].count == 4  # 2 usable points x 2 price columns, pooled
    assert s["price:raw"].mean == pytest.approx((60_000.1 + 60_000.0 + 60_000.3 + 60_000.2) / 4)
    assert s["aux:mid_return"].count == 2
    assert s["size:raw"].mean == pytest.approx(2.5)
    assert s["price:ticks"].mean == pytest.approx(0.0)
    assert s["aux:update_count"].count == 2 and s["aux:update_count"].mean == 0.5
    assert s["aux:net_ofi_deep"].count == 2 and s["aux:net_ofi_deep"].mean == 1.0


def test_day_stats_never_include_nan():
    cache = {
        "price": np.array([[600_001, 600_000]] * 3, np.int32),
        "size": np.ones((3, 2), np.float32),
        "block": np.array([-1, 0, 0], np.int32),
        "net_ofi": np.array([np.nan, np.nan, 1.0], np.float32),
        "absolute_ofi_sum": np.array([np.nan, 0.0, 1.0], np.float32),
        "net_ofi_deep": np.array([np.nan, 0.0, 1.0], np.float32),
        "update_count": np.array([-1, 0, 1], np.int32),
        "book_age_ms": np.array([-1, 0, 1], np.int32),
    }
    with pytest.raises(ValueError, match="net_ofi"):
        day_stats(cache, scale=10)


def test_features_stage_fails_on_a_zero_level_sigma(tmp_path):
    import json

    from hft.features.stage import _check_level_sigma

    (tmp_path / "stats").mkdir()
    days = [D0 + timedelta(days=i) for i in range(6)]
    for d in days:
        stats = {k: moments([1.0, 2.0]).to_dict() for k in STAT_KEYS}
        stats["size:log1p"] = Moments(count=4, mean=1.0, m2=0.0).to_dict()
        (tmp_path / "stats" / f"{d:%Y-%m-%d}.json").write_text(json.dumps(stats))
    with pytest.raises(ZeroSigmaError, match="size:log1p"):
        _check_level_sigma(tmp_path, days, 5)
