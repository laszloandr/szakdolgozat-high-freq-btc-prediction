"""The forward return of the raw mid and its three classes (ADR 0003 B1, B2, C4, C7; D2).

    r(t) = mid(t + H) / mid(t) - 1
    UP if r > +θ, DOWN if r < -θ, FLAT otherwise (|r| = θ is FLAT)

The input is `mid2 = ask_0 + bid_0` in ticks (twice the mid, int64, exact) from the feature cache,
never a representation or a normalised value: the functions refuse float input (C7). With
`d = mid2[t+h] - mid2[t]` the comparison `r > θ` is evaluated as `d * 1e4 > θ_bps * mid2[t]`,
exact in float64 for these magnitudes.

A label at `t` exists only if `t` is usable (`block[t] >= 0`) and `t + h` lies in the same
continuous run of one block inside the day's arrays (the same UTC day). Otherwise it is -1.
"""

import numpy as np

DOWN, FLAT, UP, NO_LABEL = 0, 1, 2, -1
ENCODING = {"DOWN": DOWN, "FLAT": FLAT, "UP": UP, "none": NO_LABEL}


def horizon_steps(horizon_s: float, grid_ms: int) -> int:
    """A horizon in seconds as a whole, positive number of grid steps."""
    ms = horizon_s * 1000
    steps = round(ms) // grid_ms
    if horizon_s <= 0 or abs(ms - round(ms)) > 1e-6 or round(ms) % grid_ms or steps < 1:
        raise ValueError(f"horizon {horizon_s} s is not a positive multiple of {grid_ms} ms")
    return steps


def _require_int(name: str, a: np.ndarray) -> None:
    if not np.issubdtype(np.asarray(a).dtype, np.integer):
        raise TypeError(f"{name} must be integer (ticks or block ids), got {np.asarray(a).dtype}")


def forward_change(
    mid2: np.ndarray, block: np.ndarray, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """`d[t] = mid2[t + steps] - mid2[t]` in half-ticks (int64) and whether label `t` exists.

    `d` is 0 where the label does not exist.
    """
    _require_int("mid2", mid2)
    _require_int("block", block)
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    mid2 = np.asarray(mid2, np.int64)
    block = np.asarray(block)
    n = len(mid2)
    d = np.zeros(n, np.int64)
    valid = np.zeros(n, bool)
    if n <= steps:
        return d, valid
    # a run is a maximal stretch of equal block ids; t and t+steps must share one
    run = np.concatenate(([0], np.cumsum(block[1:] != block[:-1])))
    ok = (block[:-steps] >= 0) & (run[steps:] == run[:-steps])
    valid[:-steps] = ok
    d[:-steps] = np.where(ok, mid2[steps:] - mid2[:-steps], 0)
    return d, valid


def classify(
    d: np.ndarray, mid2: np.ndarray, valid: np.ndarray, threshold_bps: float
) -> np.ndarray:
    """Classes (int8) from the change `d` and the base `mid2`, both in half-ticks."""
    _require_int("d", d)
    _require_int("mid2", mid2)
    if threshold_bps < 0:
        raise ValueError(f"threshold must be non-negative, got {threshold_bps}")
    scaled = d.astype(np.float64) * 1e4
    bound = threshold_bps * mid2.astype(np.float64)
    y = np.full(len(d), FLAT, np.int8)
    y[scaled > bound] = UP
    y[scaled < -bound] = DOWN
    y[~valid] = NO_LABEL
    return y


def labels(mid2: np.ndarray, block: np.ndarray, steps: int, threshold_bps: float) -> np.ndarray:
    """One day's labels: DOWN 0, FLAT 1, UP 2, no label -1 (int8)."""
    if threshold_bps < 0:
        raise ValueError(f"threshold must be non-negative, got {threshold_bps}")
    d, valid = forward_change(mid2, block, steps)
    return classify(d, np.asarray(mid2, np.int64), valid, threshold_bps)
