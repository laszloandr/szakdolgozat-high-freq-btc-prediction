"""Continuity blocks of a day's per-message rows (docs/project/data-contract.md, "Gaps"; D3).

A break comes before row `i` if the step from row `i-1` exceeds the gap threshold, if `segment`
changes, or if either row has `valid = false`. A block is a stretch of rows without a break.
Windows, label horizons and per-message OFI never cross a block boundary. Nothing is filled or
dropped.
"""

import numpy as np

UNUSABLE = -1


def block_ids(
    ts_ms: np.ndarray, segment: np.ndarray, valid: np.ndarray, gap_max_ms: int
) -> np.ndarray:
    """Block id per row (int32, increasing within the day); `UNUSABLE` where `valid = false`.

    A step of exactly `gap_max_ms` is not a break; only a longer one is.
    """
    n = len(ts_ms)
    if n == 0:
        return np.empty(0, np.int32)
    step = np.diff(ts_ms)
    if (step < 0).any():
        raise ValueError("ts must be non-decreasing within a day")
    brk = np.zeros(n, bool)
    brk[1:] = (step > gap_max_ms) | (segment[1:] != segment[:-1]) | ~valid[1:] | ~valid[:-1]
    ids = np.cumsum(brk).astype(np.int32)
    ids[~valid] = UNUSABLE
    return ids
