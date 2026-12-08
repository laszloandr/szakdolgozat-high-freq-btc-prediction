"""Per-day sufficient statistics, their causal merge, and the z-score (D1; ADR 0002 A5–A9).

Replaces the original `II_preprocessing_normalize_data.py`, whose statistics included the day being
normalised (D1) and which stored half-precision floats (D15).

- `day_stats` computes count, mean and M2 over one day's usable grid points, for every
  representation in one pass: prices pooled per kind (`raw`, `ticks`, `bps`), sizes pooled per kind
  (`raw`, `log1p`) (decision 14), and each auxiliary column on its own.
- `stats_for(D)` merges days `D-k … D-1` only, with the pairwise (Chan) formula, which stays exact
  for prices near 1e5. A day without all `k` previous days has no statistics (warm-up).
- `zscore` scales with them. On the level block a zero or non-finite σ is a data error (decision
  15); an auxiliary column uses `max(σ, floor)` and reports when the floor binds.

These are causal online statistics: day D uses only inputs from before D, as a live system would, so
they are computed for every day, val and test included (.claude/rules/data-separation.md).
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import date, timedelta

import numpy as np

from hft.features.represent import (
    AUX_COLUMNS,
    PRICE_REPRS,
    VOLUME_REPRS,
    aux_column,
    prices,
    volumes,
)

STAT_KEYS = (
    tuple(f"price:{r}" for r in PRICE_REPRS)
    + tuple(f"size:{r}" for r in VOLUME_REPRS)
    + tuple(f"aux:{c}" for c in AUX_COLUMNS)
)


class MissingStatsError(LookupError):
    """A day lacks one of its `k` previous days (warm-up or a missing day)."""


class ZeroSigmaError(ValueError):
    """The level block has zero or non-finite variance over the statistic days: a data error."""


@dataclass(frozen=True)
class Moments:
    count: int
    mean: float
    m2: float  # sum of squared deviations from the mean

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / self.count) if self.count else float("nan")

    @classmethod
    def of(cls, x: np.ndarray) -> Moments:
        x = np.asarray(x, dtype=np.float64).ravel()
        if len(x) == 0:
            return cls(0, 0.0, 0.0)
        mean = float(x.mean())
        return cls(len(x), mean, float(((x - mean) ** 2).sum()))

    def merge(self, other: Moments) -> Moments:
        if other.count == 0:
            return self
        if self.count == 0:
            return other
        n = self.count + other.count
        delta = other.mean - self.mean
        mean = self.mean + delta * other.count / n
        m2 = self.m2 + other.m2 + delta * delta * self.count * other.count / n
        return Moments(n, mean, m2)

    @classmethod
    def merge_all(cls, parts: Iterable[Moments]) -> Moments:
        out = cls(0, 0.0, 0.0)
        for p in parts:
            out = out.merge(p)
        return out

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, float]) -> Moments:
        return cls(int(d["count"]), float(d["mean"]), float(d["m2"]))


def day_stats(cache: Mapping[str, np.ndarray], scale: int) -> dict[str, Moments]:
    """Moments of every representation over the day's usable grid points (block >= 0)."""
    usable = cache["block"] >= 0
    price, size = cache["price"][usable], cache["size"][usable]
    out: dict[str, Moments] = {}
    for r in PRICE_REPRS:
        out[f"price:{r}"] = Moments.of(prices(price, scale, r))
    for r in VOLUME_REPRS:
        out[f"size:{r}"] = Moments.of(volumes(size, r))
    for c in AUX_COLUMNS:
        x = aux_column(cache, c)[usable]
        if np.isnan(x).any():
            raise ValueError(f"auxiliary column {c} is undefined at a usable grid point")
        out[f"aux:{c}"] = Moments.of(x)
    return out


def stats_for(
    day: date, by_day: Mapping[date, Mapping[str, Moments]], k: int
) -> dict[str, Moments]:
    """Statistics for normalising `day`: days `day-k … day-1` merged; never `day` or later."""
    previous = [day - timedelta(days=i) for i in range(k, 0, -1)]
    missing = [d for d in previous if d not in by_day]
    if missing:
        raise MissingStatsError(
            f"{day}: no statistics for {', '.join(map(str, missing))} (warm-up or missing day)"
        )
    return {key: Moments.merge_all(by_day[d][key] for d in previous) for key in STAT_KEYS}


def zscore(
    x: np.ndarray, m: Moments, *, level: bool, floor: float | None = None
) -> tuple[np.ndarray, bool]:
    """`(x - mean) / σ`; returns the scaled values and whether a floor bound σ.

    Level block: no floor; σ = 0 or non-finite raises `ZeroSigmaError`. Auxiliary column: a floor
    in the column's own unit is required and σ is `max(σ, floor)`.
    """
    sigma = m.std
    if level:
        if floor is not None:
            raise ValueError("the level block has no σ floor (decision 15)")
        if not math.isfinite(sigma) or sigma == 0.0:
            raise ZeroSigmaError(f"level block σ is {sigma} over the statistic days")
        return (x - m.mean) / sigma, False
    if floor is None or not floor > 0:
        raise ValueError("an auxiliary column needs a positive σ floor (decision 15)")
    if not math.isfinite(sigma):
        raise ValueError(f"auxiliary column σ is {sigma}")
    bound = sigma < floor
    return (x - m.mean) / max(sigma, floor), bound
