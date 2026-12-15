"""The four baselines of evaluation-protocol.md: what can be had without learning anything.

They read `WindowDataset.state`, raw quantities at the decision point and before it. `persistence`
and `imbalance_l1` are rules without probabilities, so they have no log-loss and no calibration.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np

from hft.datasets.windows import PointState
from hft.labels.forward import DOWN, FLAT, UP, classify
from hft.models.base import Forecast


def _frequencies(counts: np.ndarray) -> tuple[float, ...]:
    counts = np.asarray(counts, np.float64)
    if counts.shape != (3,) or (counts <= 0).any():
        raise ValueError(f"need a positive train count for every class, got {counts.tolist()}")
    return tuple((counts / counts.sum()).tolist())


@dataclass(frozen=True)
class Majority:
    """Always the most frequent train class. Its probabilities are the train frequencies, so its
    log-loss is what knowing only the class balance gives."""

    frequencies: tuple[float, ...]

    @classmethod
    def fit(cls, counts: np.ndarray) -> Self:
        return cls(_frequencies(counts))

    def predict(self, s: PointState) -> Forecast:
        n = len(s.mid2)
        return Forecast(
            pred=np.full(n, int(np.argmax(self.frequencies)), np.int8),
            log_proba=np.tile(np.log(self.frequencies), (n, 1)),
        )


@dataclass(frozen=True)
class Stratified:
    """A random class with the train frequencies, from `seed`."""

    frequencies: tuple[float, ...]
    seed: int

    @classmethod
    def fit(cls, counts: np.ndarray, seed: int) -> Self:
        return cls(_frequencies(counts), seed)

    def predict(self, s: PointState) -> Forecast:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 6]))
        return Forecast(pred=rng.choice(3, size=len(s.mid2), p=self.frequencies).astype(np.int8))


@dataclass(frozen=True)
class Persistence:
    """The class of the return over the previous horizon, with the label's threshold. FLAT where
    that return does not exist: the rule then has no signal (ADR 0006 A4)."""

    threshold_bps: float

    def predict(self, s: PointState) -> Forecast:
        pred = classify(s.past_change, s.past_mid2, s.has_past, self.threshold_bps)
        return Forecast(pred=np.where(s.has_past, pred, FLAT).astype(np.int8))


@dataclass(frozen=True)
class ImbalanceL1:
    """UP at or above one cut-off of the level-1 imbalance, DOWN at or below the other."""

    down: float
    up: float

    @classmethod
    def fit(cls, obi: np.ndarray, y: np.ndarray) -> Self:
        return cls(*best_cutoffs(obi, y))

    def predict(self, s: PointState) -> Forecast:
        pred = np.full(len(s.obi_l1), FLAT, np.int8)
        pred[s.obi_l1 <= self.down] = DOWN
        pred[s.obi_l1 >= self.up] = UP
        return Forecast(pred=pred)


def best_cutoffs(obi: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The cut-offs `down < up`, both observed values, with the highest directional F1. Exact: each
    class's F1 depends on its own cut-off only, so one pass over the sorted values finds the best
    pair."""
    values, at = np.unique(np.asarray(obi, np.float64), return_inverse=True)
    if len(values) < 2:
        raise ValueError("the imbalance needs at least two distinct values")
    y = np.asarray(y)
    n = np.bincount(at)
    ups, downs = np.bincount(at, weights=y == UP), np.bincount(at, weights=y == DOWN)
    f_down = 2 * np.cumsum(downs) / (np.cumsum(n) + downs.sum())
    f_up = 2 * np.cumsum(ups[::-1])[::-1] / (np.cumsum(n[::-1])[::-1] + ups.sum())
    best_down = np.maximum.accumulate(f_down)  # the best DOWN cut-off at or below each value
    i = int(np.argmax(best_down[:-1] + f_up[1:]))
    return float(values[int(np.argmax(f_down[: i + 1]))]), float(values[i + 1])
