"""Price and volume representations and derived auxiliary columns (hft.features.represent)."""

import numpy as np
import pytest

from hft.features.represent import (
    AUX_COLUMNS,
    DIAGNOSTIC_AUX,
    MODEL_AUX,
    aux_column,
    level_block,
    mid_half_ticks,
)

SCALE = 10  # tick 0.1


def book(bid0=600_000, ask0=600_001, sizes=None, depth=10):
    """Price ticks and sizes in cache order: ask_0, bid_0, ask_1, bid_1, …"""
    price = np.zeros((1, 2 * depth), np.int32)
    for i in range(depth):
        price[0, 2 * i] = ask0 + i
        price[0, 2 * i + 1] = bid0 - i
    size = np.array([sizes or [1.0 + k for k in range(2 * depth)]], np.float32)
    return price, size


def test_layout_is_ask_p_ask_s_bid_p_bid_s_per_level():
    price, size = book()
    x = level_block(price, size, SCALE, "raw", "raw")
    assert x.shape == (1, 40)
    assert x[0, :4].tolist() == pytest.approx([60_000.1, 1.0, 60_000.0, 2.0])
    assert x[0, 4:8].tolist() == pytest.approx([60_000.2, 3.0, 59_999.9, 4.0])


def test_raw_price_equals_the_stored_decimal_exactly():
    price, size = book()
    assert level_block(price, size, SCALE, "raw", "raw")[0, 0] == 60_000.1


def test_ticks_are_signed_distances_from_mid():
    price, size = book()
    x = level_block(price, size, SCALE, "ticks", "raw")
    assert x[0, 0] == 0.5 and x[0, 2] == -0.5  # one-tick spread: mid is half a tick away
    assert x[0, 36] == 9.5 and x[0, 38] == -9.5


def test_ticks_unchanged_when_every_price_shifts():
    price, size = book()
    a = level_block(price, size, SCALE, "ticks", "raw")
    b = level_block(price + 12_345, size, SCALE, "ticks", "raw")
    assert np.array_equal(a, b)


def test_bps_relative_to_mid():
    price, size = book(bid0=599_999, ask0=600_001)  # mid 60,000.0
    x = level_block(price, size, SCALE, "bps", "raw")
    assert x[0, 0] == pytest.approx(0.1 / 60_000 * 1e4)


def test_bps_unchanged_when_every_price_scales():
    price, size = book(bid0=599_999, ask0=600_001)
    a = level_block(price, size, SCALE, "bps", "raw")
    b = level_block(price * 2, size, SCALE, "bps", "raw")
    assert np.allclose(a, b)


def test_log1p_sizes():
    price, size = book()
    x = level_block(price, size, SCALE, "raw", "log1p")
    assert x[0, 1] == pytest.approx(np.log1p(1.0)) and x[0, 3] == pytest.approx(np.log1p(2.0))


def test_unknown_representation_is_rejected():
    price, size = book()
    with pytest.raises(ValueError):
        level_block(price, size, SCALE, "usd", "raw")


def test_obi_l1_and_l10_use_raw_sizes():
    price, size = book()
    cache = {"price": price, "size": size}
    # ask_0 size 1, bid_0 size 2
    assert aux_column(cache, "obi_l1")[0] == pytest.approx((2 - 1) / 3)
    asks, bids = size[0, 0::2].sum(), size[0, 1::2].sum()
    assert aux_column(cache, "obi_l10")[0] == pytest.approx((bids - asks) / (bids + asks))


def test_mid_return_defined_on_usable_points_only():
    # point 0: first of the block (edge rule, -1); points 1, 2 usable; point 3 in a gap
    price = np.array(
        [[600_001, 600_000], [600_003, 600_002], [600_005, 600_004], [600_009, 600_008]], np.int32
    )
    cache = {"price": price, "block": np.array([-1, 3, 3, -1], np.int32)}
    r = aux_column(cache, "mid_return")
    assert np.isnan(r[0]) and np.isnan(r[3])
    assert r[1] == pytest.approx(1_200_005 / 1_200_001 - 1)  # previous point is the block's first
    assert r[2] == pytest.approx(1_200_009 / 1_200_005 - 1)


def test_mid_half_ticks_is_exact():
    price, _ = book()
    assert mid_half_ticks(price)[0] == 1_200_001


def test_stored_aux_columns_pass_through_as_float64():
    cache = {"update_count": np.array([2, 0], np.int32)}
    out = aux_column(cache, "update_count")
    assert out.dtype == np.float64 and out.tolist() == [2.0, 0.0]


def test_schema_order():
    assert AUX_COLUMNS == (
        "mid_return",
        "obi_l1",
        "obi_l10",
        "net_ofi",
        "absolute_ofi_sum",
        "net_ofi_deep",
        "update_count",
        "book_age_ms",
    )


def test_regime_dependent_columns_are_never_model_inputs():
    assert DIAGNOSTIC_AUX == ("update_count", "book_age_ms")
    assert MODEL_AUX == (
        "mid_return",
        "obi_l1",
        "obi_l10",
        "net_ofi",
        "absolute_ofi_sum",
        "net_ofi_deep",  # decision 26
    )
    assert set(MODEL_AUX) | set(DIAGNOSTIC_AUX) == set(AUX_COLUMNS)
