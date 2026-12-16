"""Replaying one day's messages: emitted rows, validity, sequence checks and integrity counts."""

import pytest
from lob_factory import ASKS10, BIDS10, DAY, DAY_MS, delta, good_day, lines, snap

from hft.data.bybit import parse_message
from hft.data.messages import ReconstructError
from hft.data.reconstruct import DayReconstructor


def replay(messages, *, levels=2, clock="ts", gap_max_ms=2000):
    rec = DayReconstructor(DAY, levels=levels, clock=clock, gap_max_ms=gap_max_ms)
    rows = [r for line in lines(messages) if (r := rec.feed(parse_message(line))) is not None]
    return rows, rec.summary()


def test_snapshot_then_deltas_emits_one_row_per_message():
    msgs = [
        snap(600, 10, [("100", "1"), ("99", "2")], [("101", "1"), ("102", "2")]),
        delta(800, 11, [("100", "3")]),  # update
        delta(1000, 12, [("100.5", "4")]),  # insert at the top
        delta(1200, 13, [], [("101", "0")]),  # delete best ask
    ]
    rows, s = replay(msgs)
    assert len(rows) == 4 == s["rows"] == s["messages"]["in_day"]
    assert all(r.valid for r in rows)
    assert rows[0].values == [100.0, 1.0, 99.0, 2.0, 101.0, 1.0, 102.0, 2.0]
    assert rows[1].values[:2] == [100.0, 3.0]
    assert rows[2].values[:4] == [100.5, 4.0, 100.0, 3.0]
    assert rows[3].values[4:] == [102.0, 2.0, None, None]
    assert [r.u for r in rows] == [10, 11, 12, 13]
    assert rows[0].ts == DAY_MS + 600 and rows[0].cts == DAY_MS + 598
    assert s["messages"] == {
        "total": 4,
        "snapshot": 1,
        "delta": 3,
        "in_day": 4,
        "before_day": 0,
        "after_day": 0,
    }
    assert s["first_ts"] == DAY_MS + 600 and s["last_ts"] == DAY_MS + 1200


def test_delete_of_a_missing_level_is_counted_but_rows_stay_valid():
    msgs = [snap(600, 10, BIDS10, ASKS10), delta(800, 11, [("1", "0")])]
    rows, s = replay(msgs)
    assert s["checks"]["delete_missing"]["count"] == 1
    assert all(r.valid for r in rows)


def test_mid_stream_snapshot_resets_the_book():
    msgs = [
        snap(600, 10, BIDS10, ASKS10),
        delta(800, 11, [("100.5", "9")]),
        snap(1000, 500, [("50", "1"), ("49", "1")], [("60", "1"), ("61", "1")]),
        delta(1200, 501, [("50", "2")]),
    ]
    rows, s = replay(msgs)
    assert rows[2].values == [50.0, 1.0, 49.0, 1.0, 60.0, 1.0, 61.0, 1.0]
    assert rows[3].values[:2] == [50.0, 2.0]
    assert all(r.valid for r in rows)
    assert s["violations"] == {}


def test_update_id_gap_invalidates_rows_until_the_next_snapshot():
    msgs = [
        snap(600, 10, BIDS10, ASKS10),
        delta(800, 11),
        delta(1000, 13),  # u=12 is missing
        delta(1200, 14),
        snap(1400, 14, BIDS10, ASKS10),
        delta(1600, 15),
    ]
    rows, s = replay(msgs)
    assert [r.valid for r in rows] == [True, True, False, False, True, True]
    assert s["violations"]["update_gap"]["count"] == 1
    assert s["violations"]["update_gap"]["examples"][0]["line"] == 3
    assert s["rows_invalid"] == 2


def test_sequence_number_must_increase_over_deltas():
    msgs = [snap(600, 10, BIDS10, ASKS10, seq=50), delta(800, 11, seq=60), delta(1000, 12, seq=60)]
    rows, s = replay(msgs)
    assert [r.valid for r in rows] == [True, True, False]
    assert s["violations"]["seq_not_increasing"]["count"] == 1


def test_delta_before_any_snapshot_is_invalid():
    msgs = [delta(100, 9), snap(600, 10, BIDS10, ASKS10), delta(800, 11)]
    rows, s = replay(msgs)
    assert [r.valid for r in rows] == [False, True, True]
    assert s["violations"]["delta_before_snapshot"]["count"] == 1


def test_clock_going_backwards_is_a_violation():
    msgs = [snap(600, 10, BIDS10, ASKS10), delta(800, 11), delta(700, 12)]
    rows, s = replay(msgs)
    assert [r.valid for r in rows] == [True, True, False]
    assert s["violations"]["ts_backwards"]["count"] == 1


def test_crossed_book_is_counted():
    msgs = [
        snap(600, 10, [("100", "1"), ("99", "1")], [("101", "1"), ("102", "1")]),
        delta(800, 11, [("101.5", "1")]),  # bid above best ask
    ]
    _, s = replay(msgs)
    assert s["checks"]["crossed_book"]["count"] == 1
    assert s["checks"]["crossed_book"]["examples"][0]["ts"] == DAY_MS + 800


def test_fewer_levels_than_requested_is_counted_and_padded():
    msgs = [snap(600, 10, [("100", "1")], [("101", "1"), ("102", "1")])]
    rows, s = replay(msgs)
    assert s["checks"]["thin_side"]["count"] == 1
    assert rows[0].values == [100.0, 1.0, None, None, 101.0, 1.0, 102.0, 1.0]


def test_nonpositive_values_are_counted_and_invalidate_until_snapshot():
    msgs = [snap(600, 10, BIDS10, ASKS10), delta(800, 11, [("99", "-1")]), delta(1000, 12)]
    rows, s = replay(msgs)
    assert s["checks"]["nonpositive"]["count"] == 1
    assert [r.valid for r in rows] == [True, False, False]


def test_gap_longer_than_threshold_is_counted_on_the_clock():
    msgs = [snap(600, 10, BIDS10, ASKS10), delta(2600, 11), delta(5000, 12)]
    _, s = replay(msgs, gap_max_ms=2000)
    assert s["checks"]["gap"]["count"] == 1  # 2000 ms is not longer than 2000 ms; 2400 ms is
    assert s["checks"]["gap"]["examples"][0]["gap_ms"] == 2400


def test_messages_outside_the_day_are_applied_but_not_emitted():
    msgs = good_day(n_deltas=3)
    rows, s = replay(msgs)
    # opening snapshot + 3 deltas inside the day; the delta and snapshot after midnight are not rows
    assert len(rows) == 4
    assert s["messages"]["after_day"] == 2
    assert s["closing_snapshot"] == {"seen": True, "matches": True}
    assert s["checks"]["snapshot_mismatch"]["count"] == 0


def test_closing_snapshot_that_disagrees_with_the_book_is_counted():
    msgs = good_day(n_deltas=3)
    msgs[-1]["data"]["b"][0][1] = "123"
    _, s = replay(msgs)
    assert s["closing_snapshot"] == {"seen": True, "matches": False}
    assert s["checks"]["snapshot_mismatch"]["count"] == 1


def test_clock_can_be_cts():
    msgs = [snap(600, 10, BIDS10, ASKS10, cts=DAY_MS - 5), delta(800, 11)]
    rows, s = replay(msgs, clock="cts")
    assert len(rows) == 1  # the snapshot's cts is before midnight
    assert s["messages"]["before_day"] == 1


def test_malformed_line_raises_with_its_content():
    with pytest.raises(ReconstructError, match="line"):
        parse_message(b'{"type": "delta"}\n')


def test_service_restart_snapshot_resets_without_a_mismatch():
    """Observed 2026-12-03: after a ~3 s outage a snapshot with u=1 arrives; the market moved."""
    msgs = [
        snap(600, 10, BIDS10, ASKS10),
        delta(800, 11, [("100.5", "9")]),
        snap(3900, 1, [("90", "1"), ("89", "1")], [("91", "1"), ("92", "1")]),
        delta(4000, 2, [("90", "2")]),
    ]
    rows, s = replay(msgs)
    assert all(r.valid for r in rows)
    assert s["checks"]["snapshot_mismatch"]["count"] == 0
    assert s["snapshots"]["restart"]["count"] == 1
    assert s["snapshots"]["restart"]["examples"][0]["line"] == 3
    assert s["violations"] == {}
    assert s["checks"]["gap"]["count"] == 1


def test_resync_snapshot_with_another_update_id_is_recorded_not_compared():
    msgs = [snap(600, 10, BIDS10, ASKS10), snap(800, 500, [("50", "1")], [("60", "1")])]
    _, s = replay(msgs)
    assert s["checks"]["snapshot_mismatch"]["count"] == 0
    assert s["snapshots"]["resync"]["count"] == 1
    assert s["snapshots"]["opening"]["count"] == 1


def test_restating_snapshot_is_compared_mid_day_too():
    msgs = [snap(600, 10, BIDS10, ASKS10), delta(800, 11), snap(800, 11, BIDS10, ASKS10[1:])]
    _, s = replay(msgs)
    assert s["snapshots"]["restatement"]["count"] == 1
    assert s["checks"]["snapshot_mismatch"]["count"] == 1


# --- segments: stretches of rows over which the book evolved continuously ---------------------


def test_one_segment_on_a_clean_day_including_the_closing_snapshot():
    rows, s = replay(good_day(n_deltas=3))
    assert [r.segment for r in rows] == [0, 0, 0, 0]
    assert s["segments"] == 1


def test_service_restart_starts_a_new_segment():
    msgs = [
        snap(600, 10, BIDS10, ASKS10),
        delta(800, 11),
        snap(3900, 1, BIDS10, ASKS10),
        delta(4000, 2),
    ]
    rows, s = replay(msgs)
    assert [r.segment for r in rows] == [0, 0, 1, 1]
    assert s["segments"] == 2


def test_resync_snapshot_starts_a_new_segment():
    msgs = [snap(600, 10, BIDS10, ASKS10), snap(800, 500, BIDS10, ASKS10), delta(1000, 501)]
    rows, _ = replay(msgs)
    assert [r.segment for r in rows] == [0, 1, 1]


def test_snapshot_restoring_the_book_after_a_violation_starts_a_new_segment():
    msgs = [
        snap(600, 10, BIDS10, ASKS10),
        delta(800, 11),
        delta(1000, 13),  # u=12 missing
        snap(1400, 13, BIDS10, ASKS10),  # same u, but the book was not known-good
        delta(1600, 14),
    ]
    rows, s = replay(msgs)
    assert [r.segment for r in rows] == [0, 0, 0, 1, 1]
    assert [r.valid for r in rows] == [True, True, False, True, True]
    assert s["segments"] == 2


def test_rows_before_the_first_snapshot_form_their_own_segment():
    msgs = [delta(100, 9), snap(600, 10, BIDS10, ASKS10), delta(800, 11)]
    rows, _ = replay(msgs)
    assert [r.segment for r in rows] == [0, 1, 1]
