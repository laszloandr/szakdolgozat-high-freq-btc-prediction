"""Per-message order flow imbalance and its sums over grid intervals (ADR 0002 B2–B4).

OFI follows Cont, Kukanov and Stoikov (2014). For consecutive messages `n-1 -> n` of one block:

    e_bid = +q_bid[n]              if P_bid[n] >  P_bid[n-1]
            q_bid[n] - q_bid[n-1]  if P_bid[n] == P_bid[n-1]
            -q_bid[n-1]            if P_bid[n] <  P_bid[n-1]
    e_ask = +q_ask[n-1]            if P_ask[n] >  P_ask[n-1]
            -(q_ask[n] - q_ask[n-1]) if P_ask[n] == P_ask[n-1]
            -q_ask[n]              if P_ask[n] <  P_ask[n-1]
    OFI[n] = e_bid + e_ask         (base asset; positive = buying pressure)

It measures changes in displayed liquidity (placements, cancellations and executions together);
it is not traded flow. Prices are compared as integer ticks, so equality is exact.
"""

import numpy as np


def ofi(
    bid_ticks: np.ndarray,
    bid_size: np.ndarray,
    ask_ticks: np.ndarray,
    ask_size: np.ndarray,
    block: np.ndarray,
) -> np.ndarray:
    """OFI per message (float64). NaN for the first message of a block and for unusable rows."""
    n = len(block)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    pb, pb0 = bid_ticks[1:], bid_ticks[:-1]
    qb, qb0 = bid_size[1:], bid_size[:-1]
    pa, pa0 = ask_ticks[1:], ask_ticks[:-1]
    qa, qa0 = ask_size[1:], ask_size[:-1]
    e_bid = np.where(pb > pb0, qb, np.where(pb == pb0, qb - qb0, -qb0))
    e_ask = np.where(pa > pa0, qa0, np.where(pa == pa0, -(qa - qa0), -qa))
    same = (block[1:] == block[:-1]) & (block[1:] >= 0)
    out[1:] = np.where(same, e_bid + e_ask, np.nan)
    return out


def interval_sums(
    values: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sum and sum of absolute values of `values[lo[k]:hi[k]]` for every interval `k`.

    NaN entries count as 0; the caller marks intervals that touch an undefined value as unusable.
    """
    v = np.nan_to_num(values, nan=0.0)
    net = np.concatenate(([0.0], np.cumsum(v)))
    absolute = np.concatenate(([0.0], np.cumsum(np.abs(v))))
    return net[hi] - net[lo], absolute[hi] - absolute[lo]
