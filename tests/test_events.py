"""Per-message order flow imbalance, Cont–Kukanov–Stoikov (hft.features.events; ADR 0002 B3)."""

import numpy as np
import pytest

from hft.features.events import interval_sums, ofi


def one(prev, cur, block=(0, 0)):
    """OFI of the second message; prev/cur = (bid_ticks, bid_size, ask_ticks, ask_size)."""
    bp, bs, ap, a_s = (np.array([p, c]) for p, c in zip(prev, cur, strict=True))
    out = ofi(
        bp.astype(np.int64),
        bs.astype(float),
        ap.astype(np.int64),
        a_s.astype(float),
        np.array(block, np.int32),
    )
    assert np.isnan(out[0])
    return out[1]


# Ask kept at 600010 ticks with size 5 unless the case is about the ask.
ASK = (600_010, 5.0)


def test_bid_price_up_adds_current_bid_size():
    # bid 60,000.0 -> 60,000.1 with size 5 -> 3: +3, not -2 (ADR 0002 example)
    assert one((600_000, 5.0, *ASK), (600_001, 3.0, *ASK)) == pytest.approx(3.0)


def test_bid_price_unchanged_adds_size_change():
    assert one((600_000, 5.0, *ASK), (600_000, 7.5, *ASK)) == pytest.approx(2.5)


def test_bid_price_down_removes_previous_bid_size():
    assert one((600_000, 5.0, *ASK), (599_999, 9.0, *ASK)) == pytest.approx(-5.0)


BID = (600_000, 5.0)


def test_ask_price_up_adds_previous_ask_size():
    assert one((*BID, 600_010, 4.0), (*BID, 600_011, 8.0)) == pytest.approx(4.0)


def test_ask_price_unchanged_subtracts_size_change():
    assert one((*BID, 600_010, 4.0), (*BID, 600_010, 6.0)) == pytest.approx(-2.0)


def test_ask_price_down_subtracts_current_ask_size():
    assert one((*BID, 600_010, 4.0), (*BID, 600_009, 1.5)) == pytest.approx(-1.5)


def test_both_sides_add_up():
    # bid +2 (size change), ask price down: -current ask size 1
    assert one((600_000, 5.0, 600_010, 4.0), (600_000, 7.0, 600_009, 1.0)) == pytest.approx(1.0)


def test_no_ofi_across_a_block_boundary_or_for_an_unusable_row():
    assert np.isnan(one((600_000, 5.0, *ASK), (600_000, 7.0, *ASK), block=(0, 1)))
    assert np.isnan(one((600_000, 5.0, *ASK), (600_000, 7.0, *ASK), block=(-1, -1)))


def test_interval_sums_three_message_example():
    # sizes 5/5 -> 15/2 -> 5/5 at unchanged prices: +13 then -13 (modelling-logic.md 3.2)
    v = np.array([np.nan, 13.0, -13.0])
    lo, hi = np.array([1]), np.array([3])
    net, absolute = interval_sums(v, lo, hi)
    assert net[0] == pytest.approx(0.0) and absolute[0] == pytest.approx(26.0)


def test_interval_sums_empty_interval_is_zero():
    v = np.array([np.nan, 1.0, 2.0])
    net, absolute = interval_sums(v, np.array([2]), np.array([2]))
    assert net[0] == 0.0 and absolute[0] == 0.0
