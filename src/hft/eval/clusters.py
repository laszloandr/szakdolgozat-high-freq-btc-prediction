"""Directional clusters: predictions read together over time, causally (ADR 0006 A8).

**Aggregate.** At each decision point, over the trailing window `(t - L, t]` with
`d = P(UP) - P(DOWN)`: the mean of `d` (its sign is the side, its size the strength), the
confidence-weighted agreement `|sum d| / sum |d|`, and the shares of UP and of DOWN votes, where a
vote needs `|d| >= vote_min`. A point has an aggregate only if every point of its window exists on
the same day: a gap or midnight restarts the history.

**Cluster.** A side opens when enough of the window votes for it and few votes against; it stays
open through FLAT and contradicting predictions until the support falls, the opposition grows or
the side turns. It begins where the rule first holds, never where its first vote was, and clusters
are not joined afterwards: both would use later predictions.

**Consistency is not correctness.** Everything above describes predictions only. Whether a cluster
was right is the label at its opening, once per cluster, so its length earns nothing. A cluster
that is held while the market turns is seen in `inside_precision`, over the points it is open.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from hft.eval.selective import utility_matrix
from hft.labels.forward import FLAT
from hft.sections.evaluation import ClusterRule, Utility

_S = 1_000_000_000
_DAY = 86_400 * _S


@dataclass(frozen=True)
class Aggregate:
    mean: np.ndarray  # float64 [n], NaN where undefined
    agreement: np.ndarray  # float64 [n] in 0 … 1, NaN where undefined
    up: np.ndarray  # float64 [n]: the share of UP votes
    down: np.ndarray
    defined: np.ndarray  # bool [n]
    start: np.ndarray  # bool [n]: the first point after a gap or midnight


@dataclass(frozen=True)
class Clusters:
    """Point indices into the series. `close` is the first point at which the cluster is known to
    be over, or the last point before a gap or midnight."""

    open: np.ndarray
    close: np.ndarray
    side: np.ndarray  # +1 UP, -1 DOWN
    cut: np.ndarray  # bool: ended by a gap, midnight or the end, so `close` was still held


def aggregate(
    ts: np.ndarray,
    p_up: np.ndarray,
    p_down: np.ndarray,
    *,
    spacing_s: float,
    scale_s: float,
    vote_min: float,
) -> Aggregate:
    """The trailing aggregate over `scale_s` at points `spacing_s` apart, in time order."""
    n = round(scale_s / spacing_s)
    if n < 1 or abs(n * spacing_s - scale_s) > 1e-9:
        raise ValueError(f"a window of {scale_s} s is no multiple of the spacing {spacing_s} s")
    ts = np.asarray(ts, np.int64)
    step = np.diff(ts)
    if (step <= 0).any():
        raise ValueError("the points must be in time order")
    start = np.ones(len(ts), bool)
    start[1:] = (step != round(spacing_s * _S)) | (ts[1:] // _DAY != ts[:-1] // _DAY)
    first = np.maximum.accumulate(np.where(start, np.arange(len(ts)), 0))
    defined = np.arange(len(ts)) - first + 1 >= n
    d = np.asarray(p_up, np.float64) - np.asarray(p_down, np.float64)

    def rolling(x: np.ndarray) -> np.ndarray:
        total = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
        out = np.full(len(x), np.nan)
        i = np.flatnonzero(defined)
        out[i] = total[i + 1] - total[i + 1 - n]
        return out

    net, weight = rolling(d), rolling(np.abs(d))
    with np.errstate(invalid="ignore", divide="ignore"):
        agreement = np.where(weight > 0, np.abs(net) / weight, 0.0)
    return Aggregate(
        mean=net / n,
        agreement=np.where(defined, agreement, np.nan),
        up=rolling(d >= vote_min) / n if vote_min > 0 else rolling(d > 0) / n,
        down=rolling(-d >= vote_min) / n if vote_min > 0 else rolling(d < 0) / n,
        defined=defined,
        start=start,
    )


def find_clusters(a: Aggregate, rule: ClusterRule) -> Clusters:
    """Walk the points once, knowing at each only what came before it."""
    opened, closed, sides, cut = [], [], [], []
    side = 0
    mean, up, down = a.mean.tolist(), a.up.tolist(), a.down.tolist()
    start = a.start.tolist()
    for i, ok in enumerate(a.defined.tolist()):
        if side and start[i]:
            closed.append(i - 1)
            cut.append(True)
            side = 0
        if not ok:
            continue
        if side:
            agree, oppose = (up[i], down[i]) if side > 0 else (down[i], up[i])
            turned = mean[i] * side <= 0
            if turned or agree < rule.close_agree or oppose > rule.close_oppose:
                closed.append(i)
                cut.append(False)
                side = 0
        if not side:
            now = 1 if mean[i] > 0 else -1 if mean[i] < 0 else 0
            agree, oppose = (up[i], down[i]) if now > 0 else (down[i], up[i])
            if now and agree >= rule.open_agree and oppose <= rule.open_oppose:
                opened.append(i)
                sides.append(now)
                side = now
    if side:
        closed.append(len(mean) - 1)
        cut.append(True)
    return Clusters(
        *(np.array(x, np.int64) for x in (opened, closed, sides)), cut=np.array(cut, bool)
    )


def episodes(
    ts: np.ndarray, y: np.ndarray, *, spacing_s: float, gap_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The true directional stretches: labels of one side with interruptions of at most `gap_s`
    and none of the other side. First and last point index, and the side. Evaluation only."""
    i = np.flatnonzero((y >= 0) & (y != FLAT))
    if not len(i):
        return (np.empty(0, np.int64),) * 3
    side = y[i] - FLAT
    new = np.ones(len(i), bool)
    apart = np.diff(ts[i]) > round((gap_s + spacing_s) * _S)
    new[1:] = apart | (side[1:] != side[:-1]) | (np.diff(ts[i] // _DAY) != 0)
    at = np.flatnonzero(new)
    return i[at], i[np.append(at[1:], len(i)) - 1], side[at].astype(np.int64)


def _spread(x: np.ndarray) -> dict[str, float] | None:
    if not len(x):
        return None
    q = np.quantile(x, [0.1, 0.5, 0.9])
    return {
        "mean": float(np.mean(x)),
        "p10": float(q[0]),
        "median": float(q[1]),
        "p90": float(q[2]),
    }


def _outcomes(y: np.ndarray, side: np.ndarray, u: Utility) -> dict[str, Any]:
    """Labels at the openings against the sides; openings without a label are not scored."""
    known = y >= 0
    y, side = y[known], side[known]
    n = len(y)
    right, opposite = int((y - FLAT == side).sum()), int((y - FLAT == -side).sum())
    return {
        "scored": n,
        "precision": right / n if n else None,
        "opposite_rate": opposite / n if n else None,
        "false_signal_rate": 1 - right / n if n else None,
        "hit_rate": right / (right + opposite) if right + opposite else None,
        "utility_per_cluster": float(utility_matrix(u)[y, side + FLAT].mean()) if n else None,
    }


def _detected(
    ts: np.ndarray, c: Clusters, start: np.ndarray, end: np.ndarray, side: np.ndarray
) -> np.ndarray:
    """For every true episode during which a cluster of its side was held, the delay in seconds."""
    out = []
    for s in (1, -1):
        mine, theirs = c.side == s, side == s
        if not mine.any() or not theirs.any():
            continue
        opened, held = ts[c.open[mine]], ts[c.close[mine] - ~c.cut[mine]]  # the last held point
        # clusters of one side never overlap: the first still held at the episode's start or later
        at = np.searchsorted(held, start[theirs])
        found = at < len(opened)
        found[found] = opened[at[found]] <= end[theirs][found]
        out.append(np.maximum(opened[at[found]] - start[theirs][found], 0) / _S)
    return np.concatenate(out) if out else np.empty(0)


def cluster_metrics(
    ts: np.ndarray,
    a: Aggregate,
    c: Clusters,
    y: np.ndarray,
    move_bps: np.ndarray,
    u: Utility,
    *,
    cost_bps: float,
    gap_s: float,
    spacing_s: float,
) -> dict[str, Any]:
    """Consistency and correctness of the clusters, side by side and kept apart."""
    y = np.asarray(y, np.int64)
    duration = (ts[c.close] - ts[c.open]) / _S
    # the side held at each point: from the opening up to, not including, the closing
    change = np.zeros(len(ts) + 1, np.int64)
    np.add.at(change, c.open, c.side)
    np.add.at(change, c.close + c.cut, -c.side)
    held = np.cumsum(change)[:-1]
    in_scored = (held != 0) & (y >= 0)
    inside = y[in_scored] - FLAT == held[in_scored]
    against = y[in_scored] - FLAT == -held[in_scored]
    defined = int(a.defined.sum())
    days = len(np.unique(ts // _DAY))

    e_open, e_close, e_side = episodes(ts, y, spacing_s=spacing_s, gap_s=gap_s)
    delay = _detected(ts, c, ts[e_open], ts[e_close], e_side)

    scored = a.defined & (y >= 0)
    direction = np.sign(a.mean[scored]).astype(np.int64)
    value = utility_matrix(u)[y[scored], direction + FLAT]
    value[direction == 0] = 0.0
    known = y[c.open] >= 0
    net = (c.side * move_bps[c.open])[known] - cost_bps
    return {
        # consistency: the predictions alone
        "clusters": len(c.open),
        "clusters_per_day": len(c.open) / days,
        "days_with_clusters": len(np.unique(ts[c.open] // _DAY)),
        "duration_s": _spread(duration),
        "time_coverage": float((held != 0).sum() / defined) if defined else 0.0,
        "mean_agreement": float(np.mean(a.agreement[a.defined])) if defined else None,
        # correctness: against what happened
        **_outcomes(y[c.open], c.side, u),
        "inside_precision": float(inside.mean()) if len(inside) else None,
        "inside_opposite_rate": float(against.mean()) if len(against) else None,
        "net_bps_per_cluster": float(net.mean()) if len(net) else None,
        "strength_weighted_utility": float((np.abs(a.mean[scored]) * value).mean())
        if scored.any()
        else None,
        "episodes": len(e_open),
        "episodes_detected": len(delay) / len(e_open) if len(e_open) else None,
        "detection_delay_s": _spread(delay),
    }


def precision_by_consistency(a: Aggregate, y: np.ndarray, edges: tuple[float, ...]) -> list[dict]:
    """Points by the share of votes for their side: is a more consistent signal right more often?"""
    y = np.asarray(y, np.int64)
    use = a.defined & (y >= 0) & (np.nan_to_num(a.mean) != 0)
    side = np.sign(a.mean[use]).astype(np.int64)
    share = np.where(side > 0, a.up[use], a.down[use])
    right, opposite = y[use] - FLAT == side, y[use] - FLAT == -side
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (share >= lo) & ((share < hi) | (hi == edges[-1]))
        n = int(m.sum())
        out.append(
            {
                "from": lo,
                "to": hi,
                "points": n,
                "precision": float(right[m].mean()) if n else None,
                "opposite_rate": float(opposite[m].mean()) if n else None,
            }
        )
    return out


def shuffled_days_null(
    ts: np.ndarray,
    y: np.ndarray,
    c: Clusters,
    u: Utility,
    *,
    spacing_s: float,
    gap_s: float,
    permutations: int,
    seed: int,
) -> dict[str, Any] | None:
    """The clusters scored with the labels of another day at the same time of day.

    The predictions keep their persistence and their daily pattern; only their link to what happened
    is cut. What does not beat this is persistent, not right. The days' volatility is cut as well,
    so `precision` also rewards knowing which days are busy; `hit_rate` looks at the direction
    alone. `detection` is the share of true episodes with a cluster of their side: a side held all
    day finds many by chance. None with fewer than two days."""
    days, at = np.unique(ts // _DAY, return_inverse=True)
    if len(days) < 2 or not len(c.open):
        return None
    slot = ((ts % _DAY) // round(spacing_s * _S)).astype(np.int64)
    table = np.full((len(days), int(slot.max()) + 1), -1, np.int64)
    table[at, slot] = y
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    e_open, e_close, e_side = episodes(ts, y, spacing_s=spacing_s, gap_s=gap_s)
    keys = {
        "precision": "precision",
        "hit_rate": "hit_rate",
        "utility": "utility_per_cluster",
        "detection": "detection",
    }

    def score(labels: np.ndarray, shift: np.ndarray | int) -> dict[str, Any]:
        found = _detected(ts, c, ts[e_open] + shift, ts[e_close] + shift, e_side)
        share = len(found) / len(e_open) if len(e_open) else None
        return _outcomes(labels, c.side, u) | {"detection": share}

    seen = score(np.asarray(y, np.int64)[c.open], 0)
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(permutations):
        other = rng.permutation(len(days))
        while (other == np.arange(len(days))).any():  # no day keeps its own labels
            other = rng.permutation(len(days))
        # the episodes of label day `other[i]` move to prediction day `i`
        shift = (days[np.argsort(other)] - days)[at[e_open]] * _DAY
        o = score(table[other[at[c.open]], slot[c.open]], shift)
        for k, name in keys.items():
            if o[name] is not None:
                draws[k].append(o[name])
    out = {}
    for k, name in keys.items():
        x, v = np.array(draws[k]), seen[name]
        if v is None or not len(x):
            out[k] = {"observed": v, "null_mean": None, "null_p95": None, "p_value": None}
            continue
        out[k] = {
            "observed": v,
            "null_mean": float(x.mean()),
            "null_p95": float(np.quantile(x, 0.95)),
            "p_value": float((1 + (x >= v).sum()) / (1 + len(x))),
        }
    return out
