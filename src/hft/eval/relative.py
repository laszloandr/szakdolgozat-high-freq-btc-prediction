"""Directional scores on the scale of their own past, and clusters on that scale (ADR 0007).

A weak model leans to one side all day and never by much: `|P(UP) - P(DOWN)| >= 0.2` is never
reached, and its raw agreement measures the lean. So every score `x` (for a network or a regression
`log P(UP) / P(DOWN)`) becomes `z = (x - median) / MAD` with the median and the median absolute
deviation of the previous days only. Where half the past equals the median, so that the MAD is 0,
the mean absolute deviation stands in. Days without enough earlier days have no `z`.

Events are scored by the signed return of their side. Four sets are kept apart:
- the openings of clusters, once per cluster, so a long one earns nothing extra;
- votes outside a cluster: points as strong as a vote while none is open, those that are about to
  open one included;
- votes inside a cluster of their side;
- the same two compared at equal strength on the same day, which asks what persistence adds.

Consistency (agreement, duration, time open) reads the predictions alone; correctness (hit rate,
gross bps) what happened after. The agreement-weighted return joins them: a mean over the clusters
in which the more consistent ones count for more, for better and for worse.
"""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from hft.eval import clusters
from hft.eval.compare import Parts, pooled
from hft.sections.evaluation import ClusterRule
from hft.sections.pilot_horizon import Relative

_S = 1_000_000_000
_DAY = 86_400 * _S
STRENGTH_EDGES = (1.25, 1.5, 2.0, 2.5, 3.0, 4.0)  # of |z| over vote_min, for the matched comparison


def standardise(x: np.ndarray, ts: np.ndarray, history_days: int) -> np.ndarray:
    """`z` per point, NaN on the first `history_days` days."""
    x = np.asarray(x, np.float64)
    _, at = np.unique(np.asarray(ts) // _DAY, return_inverse=True)
    z = np.full(len(x), np.nan)
    for k in range(history_days, int(at.max(initial=-1)) + 1):
        past = x[(at >= k - history_days) & (at < k)]
        centre = np.median(past)
        away = np.abs(past - centre)
        scale = np.median(away) or away.mean()
        z[at == k] = (x[at == k] - centre) / scale if scale > 0 else 0.0
    return z


def strongest(z: np.ndarray, ts: np.ndarray, history_days: int, share: float) -> np.ndarray:
    """Points whose `|z|` exceeds the `1 - share` quantile of the previous `history_days` days
    that have a `z`: what could be acted on live. Its realised share may differ from `share`."""
    size = np.abs(z)
    _, at = np.unique(np.asarray(ts) // _DAY, return_inverse=True)
    out = np.zeros(len(z), bool)
    for k in range(2 * history_days, int(at.max(initial=-1)) + 1):
        past = size[(at >= k - history_days) & (at < k)]
        today = at == k
        out[today] = size[today] > np.quantile(past, 1 - share)
    return out


@dataclass(frozen=True)
class Events:
    """Points a side was taken at: indices into the series and the sides (+1, -1)."""

    at: np.ndarray
    side: np.ndarray
    weight: np.ndarray | None = None


def parts(e: Events, bps: np.ndarray, day: np.ndarray, days: int, what: str) -> np.ndarray:
    """[2, days]: the daily sum and count of `gross` (signed bps) or `hit` (right side among the
    moves). Events without a known outcome are left out."""
    move = bps[e.at]
    gain = e.side * move
    use = np.isfinite(move) & ((move != 0) | (what == "gross"))
    value = np.where(use, gain if what == "gross" else gain > 0, 0.0)
    w = use.astype(np.float64) * (1.0 if e.weight is None else e.weight)
    return np.stack([np.bincount(day[e.at], value * w, days), np.bincount(day[e.at], w, days)])


def stack(rows: list[np.ndarray]) -> Parts:
    x = np.stack(rows)
    return x[:, 0], x[:, 1]


def _matched(
    inside: Events, alone: Events, z: np.ndarray, day: np.ndarray, vote_min: float
) -> tuple[Events, Events]:
    """Both sets restricted to the (day, strength) cells they share, the isolated points weighted
    to the mix of those inside."""
    n = len(STRENGTH_EDGES) + 1

    def cell(e: Events) -> np.ndarray:
        return day[e.at] * n + np.digitize(np.abs(z[e.at]) / vote_min, STRENGTH_EDGES)

    a, b = cell(inside), cell(alone)
    size = int(max(a.max(initial=0), b.max(initial=0))) + 1
    count_a, count_b = np.bincount(a, minlength=size), np.bincount(b, minlength=size)
    return (
        replace(inside, weight=(count_b[a] > 0).astype(np.float64)),
        replace(alone, weight=count_a[b] / np.maximum(count_b[b], 1)),
    )


def _null(
    opened: list[Events], bps: np.ndarray, ts: np.ndarray, first: int, spacing_s: float, **kw: int
) -> dict[str, Any]:
    """The openings scored with another day's returns at the same time of day: what is persistent
    but unrelated to the market reaches this too. One-sided p-values of the seeds' mean."""
    days, at = np.unique(ts // _DAY, return_inverse=True)
    slot = (ts % _DAY) // round(spacing_s * _S)
    table = np.full((len(days), int(slot.max()) + 1), np.nan)
    table[at, slot] = bps
    live = np.arange(first, len(days))
    if len(live) < 2 or any(not len(e.at) for e in opened):
        return {"gross": None, "hit": None}
    rng = np.random.default_rng(np.random.SeedSequence([kw["seed"], 9]))

    def score(other: np.ndarray) -> tuple[float, float]:
        gross, hit = [], []
        for e in opened:
            move = table[other[at[e.at]], slot[e.at]]
            gain = (e.side * move)[np.isfinite(move)]
            gross.append(gain.mean() if len(gain) else np.nan)
            moved = gain[gain != 0]
            hit.append((moved > 0).mean() if len(moved) else np.nan)
        return float(np.mean(gross)), float(np.mean(hit))

    seen = score(np.arange(len(days)))
    draws = []
    for _ in range(kw["permutations"]):
        other = np.arange(len(days))
        while (other[live] == live).any():  # no day keeps its own returns
            other[live] = rng.permutation(live)
        draws.append(score(other))
    out = {}
    for i, name in enumerate(("gross", "hit")):
        x = np.array(draws)[:, i]
        x = x[np.isfinite(x)]
        out[name] = (
            {"mean": float(x.mean()), "p_value": float((1 + (x >= seen[i]).sum()) / (1 + len(x)))}
            if len(x) and np.isfinite(seen[i])
            else None
        )
    return out


def cluster_report(
    zs: list[np.ndarray],
    ts: np.ndarray,
    bps: np.ndarray,
    rule: ClusterRule,
    rel: Relative,
    *,
    scale_s: float,
    spacing_s: float,
    permutations: int,
    **kw: Any,
) -> dict[str, Any]:
    """Clusters of one scorer, one series per seed, at one scale. `kw`: the settings of
    `compare.pooled`."""
    days, day = np.unique(ts // _DAY, return_inverse=True)
    n_days = len(days)
    sets: dict[str, list[Events]] = {k: [] for k in ("open", "alone", "in_m", "alone_m", "agreed")}
    duration, agreement, time_open, count, votes = [], [], [], 0, []
    for z in zs:
        known = np.isfinite(z)
        clipped = np.clip(np.where(known, z, 0.0), -rel.clip, rel.clip)
        a = clusters.aggregate(
            ts,
            clipped,
            np.zeros(len(z)),
            spacing_s=spacing_s,
            scale_s=scale_s,
            vote_min=rel.vote_min,
        )
        a = replace(a, defined=a.defined & known)
        c = clusters.find_clusters(a, rule)
        held = np.zeros(len(ts) + 1, np.int64)
        np.add.at(held, c.open, c.side)
        np.add.at(held, c.close + c.cut, -c.side)
        held = np.cumsum(held)[:-1]
        side = np.sign(clipped).astype(np.int64)
        vote = a.defined & (np.abs(clipped) >= rel.vote_min)
        opened = Events(c.open, c.side)
        alone = np.flatnonzero(vote & (held == 0))
        inside = np.flatnonzero(vote & (held == side) & (held != 0))
        alone, inside = Events(alone, side[alone]), Events(inside, side[inside])
        in_m, alone_m = _matched(inside, alone, clipped, day, rel.vote_min)
        for k, e in (
            ("open", opened),
            ("alone", alone),
            ("in_m", in_m),
            ("alone_m", alone_m),
            ("agreed", replace(opened, weight=a.agreement[c.open])),
        ):
            sets[k].append(e)
        duration.append((ts[c.close] - ts[c.open]) / _S)
        agreement.append(a.agreement[c.open])
        points = int(a.defined.sum())
        time_open.append(float((held != 0).sum() / points) if points else 0.0)
        votes.append(float(vote.sum() / points) if points else 0.0)
        count += len(c.open)

    def of(name: str, what: str) -> Parts:
        return stack([parts(e, bps, day, n_days, what) for e in sets[name]])

    scored_days = max(n_days - rel.history_days, 0)
    duration, agreement = np.concatenate(duration), np.concatenate(agreement)
    out: dict[str, Any] = {
        "clusters": count,
        "clusters_per_day": count / (len(zs) * scored_days) if scored_days else 0.0,
        "vote_share": float(np.mean(votes)),
        "time_open": float(np.mean(time_open)),
        "duration_s": {
            "median": float(np.median(duration)),
            "p90": float(np.quantile(duration, 0.9)),
        }
        if count
        else None,
        "agreement_at_opening": float(agreement.mean()) if count else None,
        "null": _null(
            sets["open"],
            bps,
            ts,
            rel.history_days,
            spacing_s,
            permutations=permutations,
            seed=kw["seed"],
        ),
    }
    for what in ("hit", "gross"):
        out[what] = {
            "cluster": pooled(of("open", what), **kw),
            "outside": pooled(of("alone", what), **kw),
            "cluster_minus_outside": pooled(of("open", what), of("alone", what), **kw),
            "matched": pooled(of("in_m", what), of("alone_m", what), **kw),
        }
    weighted = pooled(of("agreed", "gross"), **kw)["value"]
    null = out["null"]["gross"]
    out["agreement_weighted_excess"] = (
        weighted - null["mean"] if weighted is not None and null else None
    )
    return out
