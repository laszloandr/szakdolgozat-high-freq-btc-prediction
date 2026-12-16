"""Evidence for the horizon and the threshold, counted per day and pooled (ADR 0003 A1–A4, C3, C6).

Per day and horizon, over the day's grid points:
- exact counts: usable points, valid labels, exact zeros, DOWN and UP per candidate threshold (FLAT
  is the rest), |r| above each cost level;
- a histogram of the non-zero |r| in bps on fixed log-spaced bins of about 1 % relative width, from
  which the pooled quantiles are read (holding every |r| would take about 12 GB);
- the exact median |r| of the day.

`summarise` pools the days in total and per publication regime (the switch day in the total only)
and shows, next to each pooled share, its spread across days (A4).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from hft.labels.forward import classify, forward_change

# Implementation constants, not configuration: the resolution of the quantiles.
BIN_RATIO = 1.01
EDGES_BPS = np.exp(np.arange(np.log(1e-3), np.log(1e4) + np.log(BIN_RATIO), np.log(BIN_RATIO)))
QUANTILES = (("q10", 0.1), ("q33", 1 / 3), ("q50", 0.5), ("q90", 0.9), ("q99", 0.99))
SPREAD = (("min", 0.0), ("q05", 0.05), ("q50", 0.5), ("q95", 0.95), ("max", 1.0))


@dataclass
class HorizonDay:
    """One horizon on one day."""

    usable: int
    valid: int
    zeros: int
    down: np.ndarray  # int64 [thresholds]
    up: np.ndarray  # int64 [thresholds]
    above: np.ndarray  # int64 [cost levels]
    hist: np.ndarray  # int64 [len(EDGES_BPS) - 1], non-zero |r| in bps
    out_of_range: int  # non-zero |r| outside the bins, counted in the end bins
    median_abs_bps: float | None


def day_evidence(
    mid2: np.ndarray,
    block: np.ndarray,
    *,
    steps: Sequence[int],
    thresholds_bps: Sequence[float],
    cost_levels_bps: Sequence[float],
) -> list[HorizonDay]:
    """The evidence of one day for each horizon in `steps` (grid steps)."""
    mid2 = np.asarray(mid2)
    usable = int((np.asarray(block) >= 0).sum())
    out = []
    for h in steps:
        d, valid = forward_change(mid2, block, h)
        dv = d[valid]
        base = mid2[valid].astype(np.float64)
        abs_bps = np.abs(dv) / base * 1e4
        nonzero = abs_bps[dv != 0]
        clipped = np.clip(nonzero, EDGES_BPS[0], EDGES_BPS[-1])
        hist, _ = np.histogram(clipped, EDGES_BPS)
        down, up = [], []
        for th in thresholds_bps:
            y = classify(dv, mid2[valid], np.ones(len(dv), bool), th)  # the label's own rule
            down.append(int((y == 0).sum()))
            up.append(int((y == 2).sum()))
        scaled = np.abs(dv).astype(np.float64) * 1e4
        above = [int((scaled > c * base).sum()) for c in cost_levels_bps]
        out.append(
            HorizonDay(
                usable=usable,
                valid=int(valid.sum()),
                zeros=int((dv == 0).sum()),
                down=np.array(down, np.int64),
                up=np.array(up, np.int64),
                above=np.array(above, np.int64),
                hist=hist.astype(np.int64),
                out_of_range=int(((nonzero < EDGES_BPS[0]) | (nonzero > EDGES_BPS[-1])).sum()),
                median_abs_bps=float(np.median(abs_bps)) if len(abs_bps) else None,
            )
        )
    return out


def spread_median_bps(price: np.ndarray, block: np.ndarray) -> float | None:
    """Median quoted spread of the day's usable points, in bps of the mid."""
    p = np.asarray(price[:, :2], np.int64)
    ok = np.asarray(block) >= 0
    if not ok.any():
        return None
    ask, bid = p[ok, 0], p[ok, 1]
    return float(np.median((ask - bid) * 2 / (ask + bid) * 1e4))


def histogram_quantile(zeros: int, hist: np.ndarray, n: int, q: float) -> float | None:
    """The q-quantile of |r| (bps) from the exact zero count and the histogram of the rest: the
    geometric centre of the bin holding it, or 0 while the zeros cover it."""
    if n == 0:
        return None
    rank = q * n
    if rank <= zeros:
        return 0.0
    cum = zeros + np.cumsum(hist)
    i = int(np.searchsorted(cum, rank, side="left"))
    i = min(i, len(hist) - 1)
    return float(np.sqrt(EDGES_BPS[i] * EDGES_BPS[i + 1]))


def _spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {name: float(np.quantile(values, q)) for name, q in SPREAD}


def _key(h: float) -> str:
    return f"{h:g}"


def _group(
    days_: list[date],
    per_day: Mapping[date, list[HorizonDay]],
    horizons_s: Sequence[float],
    thresholds_bps: Sequence[float],
    cost_levels_bps: Sequence[float],
) -> dict[str, Any]:
    horizons = []
    for i, h in enumerate(horizons_s):
        hd = [per_day[d][i] for d in days_]
        usable = sum(x.usable for x in hd)
        valid = sum(x.valid for x in hd)
        zeros = sum(x.zeros for x in hd)
        hist = np.sum([x.hist for x in hd], axis=0) if hd else np.zeros(len(EDGES_BPS) - 1)
        down = np.sum([x.down for x in hd], axis=0) if hd else np.zeros(len(thresholds_bps))
        up = np.sum([x.up for x in hd], axis=0) if hd else np.zeros(len(thresholds_bps))
        above = np.sum([x.above for x in hd], axis=0) if hd else np.zeros(len(cost_levels_bps))
        with_labels = [x for x in hd if x.valid]

        def share(count: float, total: int = valid) -> float | None:
            return float(count) / total if total else None

        classes = []
        for k, th in enumerate(thresholds_bps):
            classes.append(
                {
                    "threshold_bps": th,
                    "down": share(down[k]),
                    "flat": share(valid - down[k] - up[k]),
                    "up": share(up[k]),
                    "daily": {
                        "down": _spread([x.down[k] / x.valid for x in with_labels]),
                        "flat": _spread(
                            [(x.valid - x.down[k] - x.up[k]) / x.valid for x in with_labels]
                        ),
                        "up": _spread([x.up[k] / x.valid for x in with_labels]),
                    },
                }
            )
        horizons.append(
            {
                "horizon_s": h,
                "usable": usable,
                "valid": valid,
                "valid_share": share(valid, usable),
                "zero_share": share(zeros),
                "abs_r_bps": {
                    name: histogram_quantile(zeros, hist, valid, q) for name, q in QUANTILES
                },
                "out_of_range": sum(x.out_of_range for x in hd),
                "daily_median_abs_bps": _spread(
                    [x.median_abs_bps for x in with_labels if x.median_abs_bps is not None]
                ),
                "classes": classes,
                "above_cost": [
                    {
                        "cost_bps": c,
                        "share": share(above[k]),
                        "daily": _spread([x.above[k] / x.valid for x in with_labels]),
                    }
                    for k, c in enumerate(cost_levels_bps)
                ],
            }
        )
    return {"days": len(days_), "horizons": horizons}


def summarise(
    per_day: Mapping[date, list[HorizonDay]],
    *,
    horizons_s: Sequence[float],
    thresholds_bps: Sequence[float],
    cost_levels_bps: Sequence[float],
    switch: date | None,
    spread_bps: Mapping[date, float | None],
) -> dict[str, Any]:
    """Pooled evidence in total and, if the publication rate switched, per regime, plus per-day
    counts."""
    all_days = sorted(per_day)
    groups = {"all": all_days}
    if switch is not None:
        groups["200ms"] = [d for d in all_days if d < switch]
        groups["100ms"] = [d for d in all_days if d > switch]
    by_day = {
        f"{d:%Y-%m-%d}": {
            _key(h): {
                "valid": x.valid,
                "zeros": x.zeros,
                "median_abs_bps": x.median_abs_bps,
                "down": x.down.tolist(),
                "up": x.up.tolist(),
                "above": x.above.tolist(),
            }
            for h, x in zip(horizons_s, per_day[d], strict=True)
        }
        for d in all_days
    }
    return {
        "regime_switch": switch and f"{switch:%Y-%m-%d}",
        "horizons_s": list(horizons_s),
        "thresholds_bps": list(thresholds_bps),
        "cost_levels_bps": list(cost_levels_bps),
        "quantile_resolution": f"log-spaced bins, ratio {BIN_RATIO} (about 1 % relative width)",
        "groups": {
            name: _group(ds, per_day, horizons_s, thresholds_bps, cost_levels_bps)
            for name, ds in groups.items()
        },
        "daily_median_spread_bps": _spread([v for v in spread_bps.values() if v is not None]),
        "by_day": by_day,
    }
