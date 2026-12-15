"""Two configurations compared on the same days (ADR 0006 A6).

Neighbouring decision points share almost all of their horizon, so points are not independent
evidence. The unit is the day: the paired daily difference, averaged over the seeds, with a circular
block bootstrap that keeps runs of neighbouring days together.

That interval holds for the seeds at hand. Another draw of seeds would move every day at once, which
resampling days cannot show, so a t-interval over the seeds' own means stands beside it.
"""

import math
from typing import Any

import numpy as np


def _resampled_days(n: int, block_days: int, samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8]))
    starts = rng.integers(0, n, (samples, -(-n // block_days)))
    return (starts[:, :, None] + np.arange(block_days)).reshape(samples, -1)[:, :n] % n


def block_interval(
    x: np.ndarray, *, block_days: int, confidence: float, samples: int, seed: int
) -> tuple[float, float] | None:
    """The bootstrap interval of the mean of daily values in day order; None below two blocks."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < 2 * block_days:
        return None
    at = _resampled_days(n, block_days, samples, seed)
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(x[at].mean(axis=1), [tail, 1 - tail])
    return float(lo), float(hi)


def t_quantile(q: float, df: int) -> float:
    """The quantile `q` > 0.5 of Student's t, by bisection on its integrated density."""
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def below(t: float) -> float:
        x = np.linspace(0.0, t, 20_001)
        return 0.5 + float(np.trapezoid(scale * (1 + x**2 / df) ** (-(df + 1) / 2), x))

    lo, hi = 0.0, 1.0
    while below(hi) < q:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if below(mid) < q else (lo, mid)
    return hi


def seed_interval(by_seed: np.ndarray, confidence: float) -> tuple[float, float] | None:
    """The t-interval of the mean over seeds; None with a single seed."""
    n = len(by_seed)
    if n < 2:
        return None
    half = t_quantile((1 + confidence) / 2, n - 1) * float(np.std(by_seed, ddof=1)) / math.sqrt(n)
    return float(np.mean(by_seed)) - half, float(np.mean(by_seed)) + half


def _verdict(
    by_seed: np.ndarray,
    interval: tuple[float, float] | None,
    seeds: tuple[float, float] | None,
    lower_is_better: bool,
    seed_noise: bool,
) -> str:
    if interval is not None and (interval[0] > 0 or interval[1] < 0):
        sign = np.sign(interval[0])
        beyond = not seed_noise or (seeds is not None and (seeds[0] > 0 or seeds[1] < 0))
        if beyond and (np.sign(by_seed) == sign).all():
            return "second better" if (sign > 0) == lower_is_better else "first better"
    return "inconclusive"


def contrast(
    first: dict[int, dict[int, float]],
    second: dict[int, dict[int, float]],
    *,
    lower_is_better: bool,
    block_days: int,
    confidence: float,
    samples: int,
    seed: int,
    seed_noise: bool,
) -> dict[str, Any]:
    """`first - second` of a daily value, given as seed -> day -> value.

    A verdict needs every seed on the same side of zero and the interval over days to exclude it;
    with `seed_noise` the interval over seeds as well. Anything else is inconclusive, which is not
    evidence that the two are equal."""
    if set(first) != set(second) or not first:
        raise ValueError(f"the seeds differ: {sorted(first)} and {sorted(second)}")
    days = sorted(next(iter(first.values())))
    for side in (first, second):
        for s, values in side.items():
            if sorted(values) != days:
                raise ValueError(f"seed {s} was not scored on the same days")
    diff = np.array([[first[s][d] - second[s][d] for d in days] for s in sorted(first)])
    by_seed = diff.mean(axis=1)
    interval = block_interval(
        diff.mean(axis=0), block_days=block_days, confidence=confidence, samples=samples, seed=seed
    )
    seeds = seed_interval(by_seed, confidence)
    verdict = _verdict(by_seed, interval, seeds, lower_is_better, seed_noise)
    return {
        "difference": float(by_seed.mean()),
        "by_seed": dict(zip(sorted(first), by_seed.tolist(), strict=True)),
        "interval": interval,
        "seed_interval": seeds,
        "days": len(days),
        "verdict": verdict,
    }


Parts = tuple[np.ndarray, np.ndarray]  # per seed and day, a sum and its count: [seeds, days]


def pooled(
    first: Parts,
    second: Parts | None = None,
    *,
    block_days: int,
    confidence: float,
    samples: int,
    seed: int,
    seed_noise: bool,
) -> dict[str, Any]:
    """A mean over events that are unevenly spread over the days, or the difference of two such
    means; higher is better. Whole days are resampled, so a day counts with its events. A part
    with one seed is compared with every seed of the other. Values are None without events. With
    `seed_noise` a single seed gives no verdict, as in `contrast`; a scorer that has no seeds is
    judged without it."""

    def means(at: np.ndarray | None) -> np.ndarray | None:
        """[seeds] or [samples, seeds]; None when some seed has no event at all."""
        out = []
        for part in (first, second) if second is not None else (first,):
            total, count = (np.asarray(x, np.float64) for x in part)
            if (count.sum(axis=1) == 0).any():
                return None
            if at is not None:
                total, count = total[:, at].sum(axis=2).T, count[:, at].sum(axis=2).T
            else:
                total, count = total.sum(axis=1), count.sum(axis=1)
            # a resample without any event of a seed says nothing
            out.append(np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0))
        return out[0] if len(out) == 1 else out[0] - out[1]

    by_seed = means(None)
    if by_seed is None:
        return {
            "value": None,
            "by_seed": [],
            "interval": None,
            "seed_interval": None,
            "verdict": "inconclusive",
        }
    n, interval = np.asarray(first[0]).shape[1], None
    if n >= 2 * block_days:
        draws = means(_resampled_days(n, block_days, samples, seed)).mean(axis=1)
        tail = (1 - confidence) / 2
        lo, hi = np.nanquantile(draws, [tail, 1 - tail])
        interval = (float(lo), float(hi)) if np.isfinite(lo) else None
    seeds = seed_interval(by_seed, confidence)
    return {
        "value": float(by_seed.mean()),
        "by_seed": by_seed.tolist(),
        "interval": interval,
        "seed_interval": seeds,
        "verdict": _verdict(by_seed, interval, seeds, False, seed_noise),
    }
