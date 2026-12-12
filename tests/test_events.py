"""Per-message OFI, Cont–Kukanov–Stoikov, and deep OFI (hft.features.events; ADR 0002 B3, A19)."""

import numpy as np
import pytest

from hft.features.events import deep_ofi, interval_sums, ofi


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


# Deep OFI (decision 26, ADR 0002 A19): CKS per level 1 … depth-1, summed. Cache column order:
# ask_0, bid_0, ask_1, bid_1, … (decision 8).
DEPTH = 10


def book(bid0=600_000, ask0=600_001, bid_sizes=None, ask_sizes=None):
    """One message: ticks [2*DEPTH] int64 and sizes [2*DEPTH], one-tick steps from the best."""
    bid_sizes = bid_sizes or [1.0 + i for i in range(DEPTH)]
    ask_sizes = ask_sizes or [1.0 + i for i in range(DEPTH)]
    ticks = np.empty(2 * DEPTH, np.int64)
    size = np.empty(2 * DEPTH)
    ticks[0::2] = ask0 + np.arange(DEPTH)
    ticks[1::2] = bid0 - np.arange(DEPTH)
    size[0::2] = ask_sizes
    size[1::2] = bid_sizes
    return ticks, size


def deep(*books, block=None):
    ticks = np.stack([b[0] for b in books])
    size = np.stack([b[1] for b in books])
    block = np.zeros(len(books), np.int32) if block is None else np.array(block, np.int32)
    return deep_ofi(ticks, size, block)


def with_level(b, col, tick=None, size=None):
    ticks, sizes = b[0].copy(), b[1].copy()
    if tick is not None:
        ticks[col] = tick
    if size is not None:
        sizes[col] = size
    return ticks, sizes


def test_deep_size_change_with_the_best_level_unchanged():
    # bid level 3 (column 7) 4 -> 6: +2; ask level 5 (column 10) 6 -> 3: +3
    a = book()
    b = with_level(with_level(a, 7, size=6.0), 10, size=3.0)
    out = deep(a, b)
    assert np.isnan(out[0]) and out[1] == pytest.approx(5.0)


def test_a_best_level_only_change_gives_zero():
    a = book()
    b = with_level(with_level(a, 0, size=50.0), 1, size=0.5)
    assert deep(a, b)[1] == 0.0


@pytest.mark.parametrize(
    ("col", "tick", "size", "expected"),
    [
        (5, 599_999, 7.0, 7.0),  # bid level 2 price up: +current size
        (5, 599_998, 7.0, 4.0),  # bid level 2 unchanged, 3 -> 7: +4
        (5, 599_997, 7.0, -3.0),  # bid level 2 price down: -previous size
        (4, 600_004, 9.0, 3.0),  # ask level 2 price up: +previous size
        (4, 600_003, 9.0, -6.0),  # ask level 2 unchanged, 3 -> 9: -6
        (4, 600_002, 9.0, -9.0),  # ask level 2 price down: -current size
    ],
)
def test_each_cks_rule_at_a_deep_level(col, tick, size, expected):
    a = book()
    assert deep(a, with_level(a, col, tick=tick, size=size))[1] == pytest.approx(expected)


def test_taking_out_the_best_bid_reindexes_every_deep_rank():
    # the best bid goes; old rank k+1 becomes rank k, one new level appears at the bottom
    a = book(bid_sizes=[1.0 + i for i in range(DEPTH)])
    b = book(bid0=599_999, bid_sizes=[2.0 + i for i in range(DEPTH)])
    old_deep_bid = sum(1.0 + i for i in range(1, DEPTH))
    assert deep(a, b)[1] == pytest.approx(-old_deep_bid)


def test_deep_ofi_is_the_sum_of_single_level_ofi_and_level_0_is_ofi():
    rng = np.random.default_rng(7)
    n = 50
    ticks = np.stack([book(600_000 + d, 600_001 + d)[0] for d in rng.integers(-2, 3, n)])
    size = rng.uniform(0.1, 5.0, (n, 2 * DEPTH))
    block = np.zeros(n, np.int32)
    block[20:] = 1
    block[35] = -1
    per_level = [
        ofi(ticks[:, 2 * k + 1], size[:, 2 * k + 1], ticks[:, 2 * k], size[:, 2 * k], block)
        for k in range(DEPTH)
    ]
    expected = np.sum(per_level[1:], axis=0)
    np.testing.assert_allclose(deep_ofi(ticks, size, block), expected, equal_nan=True)
    assert np.isnan(deep_ofi(ticks, size, block)[[0, 20, 35, 36]]).all()


def test_no_deep_ofi_across_a_block_boundary_or_for_an_unusable_row():
    a = book()
    b = with_level(a, 7, size=6.0)
    assert np.isnan(deep(a, b, block=(0, 1))[1])
    assert np.isnan(deep(a, b, block=(-1, -1))[1])


def test_deep_ofi_needs_at_least_two_levels():
    with pytest.raises(ValueError, match="level"):
        deep_ofi(np.zeros((2, 2), np.int64), np.ones((2, 2)), np.zeros(2, np.int32))
