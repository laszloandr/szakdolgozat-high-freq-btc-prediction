"""Block ids from gaps, segment changes and invalid rows (hft.data.gaps; D3)."""

import numpy as np
import pytest

from hft.data.gaps import block_ids


def ids(ts, segment=None, valid=None, gap_ms=2000):
    ts = np.array(ts, dtype=np.int64)
    n = len(ts)
    seg = np.zeros(n, np.int32) if segment is None else np.array(segment, np.int32)
    ok = np.ones(n, bool) if valid is None else np.array(valid, bool)
    return block_ids(ts, seg, ok, gap_ms).tolist()


def same_block(b, i, j):
    return b[i] >= 0 and b[i] == b[j]


def test_continuous_rows_form_one_block():
    b = ids([0, 100, 200, 300])
    assert b[0] >= 0 and len(set(b)) == 1


def test_step_over_threshold_starts_new_block():
    b = ids([0, 100, 2101, 2200])
    assert same_block(b, 0, 1) and same_block(b, 2, 3) and not same_block(b, 1, 2)


def test_step_exactly_at_threshold_is_not_a_break():
    b = ids([0, 2000, 4000])
    assert len(set(b)) == 1


def test_segment_change_starts_new_block():
    b = ids([0, 100, 200, 300], segment=[0, 0, 1, 1])
    assert same_block(b, 0, 1) and same_block(b, 2, 3) and not same_block(b, 1, 2)


def test_invalid_row_is_unusable_and_separates_its_neighbours():
    b = ids([0, 100, 200, 300, 400], valid=[True, True, False, True, True])
    assert b[2] == -1
    assert same_block(b, 0, 1) and same_block(b, 3, 4) and not same_block(b, 1, 3)


def test_nothing_is_dropped_or_added():
    ts = [0, 50, 5000, 5100]
    assert len(ids(ts)) == len(ts)


def test_empty_day():
    assert ids([]) == []


def test_decreasing_ts_is_rejected():
    with pytest.raises(ValueError):
        ids([0, 200, 100])
