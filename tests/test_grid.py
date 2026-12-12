"""As-of resampling to the 200 ms grid, interval aggregates and the edge rule (features.grid)."""

from datetime import date

import numpy as np
import pytest
from book_factory import book_row, frame, midnight_ms

from hft.features.grid import build_day

DAY = date(2025, 5, 1)
B = book_row(60_000.0, 60_000.1)


def grid(ts, books=None, **kw):
    books = books or [B] * len(ts)
    args = {"grid_ms": 200, "gap_max_ms": 2000, "tick": 0.1}
    args.update({k: kw.pop(k) for k in list(kw) if k in args})
    return build_day(frame(DAY, ts, books, **kw), DAY, **args)


def sized(bid0_size, ask0_size, bid0=60_000.0):
    bs = [bid0_size] + [2.0] * 9
    as_ = [ask0_size] + [2.0] * 9
    return book_row(bid0, round(bid0 + 0.1, 1), bs, as_)


def test_grid_points_span_first_to_last_row():
    g = grid([150, 390, 1000])
    ms = (g.ts_ns // 1_000_000) - midnight_ms(DAY)
    assert ms.tolist() == [200, 400, 600, 800, 1000]


def test_index_is_regular_in_time():
    g = grid(list(range(100, 5000, 130)))
    assert (np.diff(g.ts_ns) == 200 * 1_000_000).all()


def test_as_of_row_is_last_with_ts_at_or_before_the_point():
    books = [sized(1, 1), sized(2, 1), sized(3, 1), sized(4, 1)]
    g = grid([301, 398, 400, 502], books)  # point 400 takes the row at exactly 400 (size 3)
    assert g.ts_ns[0] // 1_000_000 - midnight_ms(DAY) == 400
    bid0_size = g.size[:, 1]
    assert bid0_size.tolist() == [3.0]


def test_equal_ts_takes_the_last_row():
    books = [sized(1, 1), sized(5, 1), sized(6, 1)]
    g = grid([200, 200, 300], books)
    assert g.size[0, 1] == 5.0


def test_prices_are_exact_integer_ticks_in_level_order():
    g = grid([200, 400])
    assert g.price.dtype == np.int32
    assert g.price[0, :4].tolist() == [600_001, 600_000, 600_002, 599_999]  # ask0, bid0, ask1, bid1
    assert g.price_names[:4] == ["ask_0_price", "bid_0_price", "ask_1_price", "bid_1_price"]


def test_price_off_the_tick_grid_is_rejected():
    bad = dict(B, bid_0_price=60_000.05)
    with pytest.raises(ValueError, match="tick"):
        grid([200, 400], [B, bad])


def test_first_point_of_a_block_is_unusable_edge_rule():
    g = grid([100, 300, 500, 700])
    assert g.block[0] == -1 and (g.block[1:] >= 0).all()


def test_points_inside_a_gap_are_unusable_and_the_next_block_starts_unusable():
    g = grid([100, 300, 500, 3000, 3200, 3400, 3600])
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    blk = dict(zip(ms, g.block.tolist(), strict=True))
    assert blk[400] >= 0
    assert all(
        blk[t] == -1 for t in range(600, 3001, 200)
    )  # inside the 2.5 s step, and 3000 = first
    assert blk[3200] >= 0 and blk[3200] != blk[400]


def test_invalid_rows_make_their_points_unusable_and_restart_the_block():
    valid = [True, True, True, False, False, True, True, True]
    g = grid([100, 300, 500, 700, 900, 1100, 1300, 1500], valid=valid)
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    blk = dict(zip(ms, g.block.tolist(), strict=True))
    assert blk[400] >= 0
    assert blk[800] == -1 and blk[1000] == -1  # as-of rows 700 and 900 are invalid
    assert blk[1200] == -1  # first point after the invalid stretch: a new block starts
    assert blk[1400] >= 0 and blk[1400] != blk[400]


def test_segment_change_starts_a_new_block():
    g = grid([100, 300, 500, 700, 900], segment=[0, 0, 0, 1, 1])
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    blk = dict(zip(ms, g.block.tolist(), strict=True))
    assert blk[400] >= 0 and blk[600] == blk[400]
    assert blk[800] == -1  # first point of the new segment's block


def test_three_message_example_aggregates():
    # 12:00:00.000 5/5, .100 15/2, .200 5/5 at unchanged prices (modelling-logic.md 3.2)
    books = [sized(5, 5), sized(5, 5), sized(15, 2), sized(5, 5)]
    g = grid([0, 200, 300, 400], books)
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    k = ms.index(400)
    assert g.update_count[k] == 2
    assert g.net_ofi[k] == pytest.approx(0.0)
    assert g.absolute_ofi_sum[k] == pytest.approx(26.0)


def test_empty_interval_inside_a_block_is_zero_activity_and_age_grows():
    g = grid([100, 300, 1500, 1700])
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    for t, age in [(600, 300), (800, 500), (1000, 700)]:
        k = ms.index(t)
        assert g.block[k] >= 0
        assert g.update_count[k] == 0 and g.net_ofi[k] == 0.0 and g.absolute_ofi_sum[k] == 0.0
        assert g.book_age_ms[k] == age


def test_unusable_points_never_carry_zero_activity():
    g = grid([100, 300, 500, 3000, 3200])
    bad = g.block < 0
    assert np.isnan(g.net_ofi[bad]).all() and np.isnan(g.absolute_ofi_sum[bad]).all()
    assert (g.update_count[bad] == -1).all() and (g.book_age_ms[bad] == -1).all()


def test_update_count_counts_every_message_top10_changes_only_changed_ones():
    deep = dict(B, ask_9_size=99.0)  # a change at level 9 only: OFI 0
    g = grid([100, 250, 450, 650], [B, B, deep, deep])
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    unchanged, level9 = ms.index(400), ms.index(600)
    assert g.update_count[unchanged] == 1 and g.top10_changes[unchanged] == 0
    assert g.update_count[level9] == 1 and g.top10_changes[level9] == 1
    assert g.net_ofi[unchanged] == 0.0 and g.net_ofi[level9] == 0.0


def test_net_ofi_deep_sees_a_deep_change_that_net_ofi_misses():
    # ask level 9 size 10 -> 99 at an unchanged price: CKS ask rule -(99 - 10) (decision 26)
    deep = dict(B, ask_9_size=99.0)
    g = grid([100, 250, 450, 650], [B, B, deep, deep])
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    unchanged, level9 = ms.index(400), ms.index(600)
    assert g.net_ofi_deep.dtype == np.float32
    assert g.net_ofi_deep[unchanged] == 0.0
    assert g.net_ofi_deep[level9] == pytest.approx(-89.0)
    assert g.net_ofi[level9] == 0.0


def test_net_ofi_deep_sums_the_messages_of_an_interval():
    # two messages in (200, 400]: bid level 1 2 -> 5 (+3), then 5 -> 4 (-1)
    b1, b2 = dict(B, bid_1_size=5.0), dict(B, bid_1_size=4.0)
    g = grid([100, 250, 300, 450], [B, b1, b2, b2])
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    assert g.net_ofi_deep[ms.index(400)] == pytest.approx(2.0)


def test_top_moves_counts_messages_that_move_a_best_price():
    # diagnostic for ADR 0002 C3: messages in the interval that changed a best bid or ask price
    up = book_row(60_000.1, 60_000.2)
    sized7 = dict(B, bid_0_size=7.0)
    g = grid([100, 250, 300, 450, 650, 850], [B, up, B, B, sized7, sized7])
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    assert g.top_moves[ms.index(400)] == 2  # up, then back down
    assert g.top_moves[ms.index(600)] == 0  # same prices
    assert g.top_moves[ms.index(800)] == 0  # a size change only
    assert (g.top_moves[g.block < 0] == -1).all()


def test_per_message_deep_flow_on_best_price_moves():
    # ADR 0002 C3: |OFI_deep| of messages that moved a best price, against all messages
    deep_only = dict(B, bid_3_size=9.0)  # bid level 3: 4 -> 9, +5, best prices unchanged
    g = grid([100, 250, 450, 650], [B, B, deep_only, deep_only])
    assert g.deep_abs_msg == pytest.approx(5.0) and g.deep_abs_msg_moved == 0.0
    up = book_row(60_000.1, 60_000.2)  # every rank re-indexes
    g2 = grid([100, 250, 450, 650], [B, B, up, up])
    assert g2.deep_abs_msg_moved == g2.deep_abs_msg > 0


def test_net_ofi_deep_zero_in_an_empty_interval_and_nan_where_unusable():
    g = grid([100, 300, 1500, 1700, 5000, 5200])
    ms = (g.ts_ns // 1_000_000 - midnight_ms(DAY)).tolist()
    assert g.net_ofi_deep[ms.index(800)] == 0.0 and g.block[ms.index(800)] >= 0
    assert np.isnan(g.net_ofi_deep[g.block < 0]).all()


def test_mid_is_float64_and_equals_raw_mid():
    g = grid([200, 400])
    mid = g.mid()
    assert mid.dtype == np.float64
    assert mid[0] == (60_000.0 + 60_000.1) / 2


def test_empty_day_is_rejected():
    with pytest.raises(ValueError):
        build_day(frame(DAY, [], []), DAY, grid_ms=200, gap_max_ms=2000, tick=0.1)
