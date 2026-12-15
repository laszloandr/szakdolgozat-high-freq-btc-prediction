"""Directional signals that need no network, from the six auxiliary features (ADR 0007).

Single signals: `obi_l1` and `obi_l10` at the decision point, `net_ofi` and `net_ofi_deep` as means
over a short trailing time. Each is positive when the book leans to UP; their size has no meaning
beyond its order.

`Logistic`: a multinomial logistic regression on trailing means of all six features. It is what the
ready-made features give together in a linear way, so a network earns its price only above it.

All of them read the rows `WindowDataset` normalises (the causal z-score), up to and including the
decision point.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np

from hft.datasets.windows import DatasetError, Points, WindowDataset
from hft.labels.forward import DOWN, FLAT, UP
from hft.models.base import Forecast, log_softmax

SINGLE = ("obi_l1", "obi_l10", "net_ofi", "net_ofi_deep")
FLOWS = ("net_ofi", "net_ofi_deep")
_RIDGE = 1e-6  # keeps the fit finite on separable data; no influence at real sample sizes


def trailing_means(ds: WindowDataset, points: Points, rows: Sequence[int]) -> np.ndarray:
    """The means of every auxiliary column over the last `rows` rows up to each point: float64
    [n, len(rows), K]. The points must be in day order, as `eval_points` gives them."""
    if max(rows) > ds.window or min(rows) < 1:
        raise DatasetError(f"trailing means over {list(rows)} rows do not fit {ds.window} rows")
    if ds.row_step != 1:
        raise DatasetError("trailing means need every grid row (row_step 1)")
    out = np.empty((len(points[1]), len(rows), len(ds.spec.aux)))
    at = 0
    for chunk in ds.consecutive_chunks(points):
        data = ds.load_chunk(chunk.days)
        for i, k in enumerate(data.days.tolist()):
            lo, hi = data.start[i], data.start[i + 1]
            j = chunk.rows[chunk.day_idx == k]
            if not data.valid[lo + j].all():
                raise DatasetError(f"{ds.days[k]}: not a valid decision point (D3)")
            # only rows in holes are undefined, and no valid window covers one
            x = np.nan_to_num(data.aux[lo:hi].astype(np.float64), posinf=0.0, neginf=0.0)
            total = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
            for r, n in enumerate(rows):
                out[at : at + len(j), r] = (total[j + 1] - total[j + 1 - n]) / n
            at += len(j)
    return out


def single_signals(last: np.ndarray, flow: np.ndarray, aux: Sequence[str]) -> dict[str, np.ndarray]:
    """The four single signals from the last row and the flow's trailing mean, both [n, K]."""
    return {c: (flow if c in FLOWS else last)[:, list(aux).index(c)] for c in SINGLE}


@dataclass(frozen=True)
class Logistic:
    """P(class) ∝ exp(w_class · x), FLAT as the reference; `x` standardised on the fit's samples."""

    mean: np.ndarray  # [p]
    scale: np.ndarray  # [p]
    weights: np.ndarray  # [p + 1, 2]: DOWN and UP, the intercept last
    iterations: int

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, *, max_iterations: int = 50) -> Self:
        """The maximum likelihood fit by Newton's method: no seed and no learning rate."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.int64)
        if x.ndim != 2 or len(x) != len(y) or set(np.unique(y).tolist()) != {DOWN, FLAT, UP}:
            raise ValueError("the fit needs one row per label and every class")
        if not np.isfinite(x).all():
            raise ValueError("the fit needs finite features")
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        z = np.column_stack([(x - mean) / scale, np.ones(len(x))])
        n, p = z.shape
        hot = np.column_stack([y == DOWN, y == UP]).astype(np.float64)
        ridge = np.full(p, _RIDGE)
        ridge[-1] = 0.0  # the intercept is free

        def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
            a = z @ w
            lp = log_softmax(np.column_stack([a[:, 0], np.zeros(n), a[:, 1]]))
            value = -lp[np.arange(n), y].mean() + 0.5 * float((ridge[:, None] * w**2).sum())
            return value, np.exp(lp[:, [DOWN, UP]])

        w = np.zeros((p, 2))
        value, prob = loss(w)
        for i in range(1, max_iterations + 1):
            gradient = z.T @ (prob - hot) / n + ridge[:, None] * w
            if np.abs(gradient).max() < 1e-8:
                return cls(mean, scale, w, i - 1)
            h = np.empty((2 * p, 2 * p))
            for a in range(2):
                for b in range(2):
                    v = prob[:, a] * ((a == b) - prob[:, b])
                    h[a * p : (a + 1) * p, b * p : (b + 1) * p] = (z * v[:, None]).T @ z / n
            h[np.diag_indices(2 * p)] += np.tile(ridge, 2)
            # columns that are combinations of others leave the direction undetermined
            step = np.linalg.lstsq(h, gradient.T.ravel(), rcond=None)[0].reshape(2, p).T
            size, slope = 1.0, float((gradient * step).sum())
            while True:
                new, new_prob = loss(w - size * step)
                if new <= value - 1e-4 * size * slope or size < 1e-6:
                    break
                size /= 2
            if size < 1e-6:  # no further descent at this precision
                return cls(mean, scale, w, i)
            w, value, prob = w - size * step, new, new_prob
        raise RuntimeError(f"the logistic regression did not converge in {max_iterations} steps")

    def predict(self, x: np.ndarray, ts: np.ndarray | None = None) -> Forecast:
        a = np.column_stack([(x - self.mean) / self.scale, np.ones(len(x))]) @ self.weights
        logits = np.column_stack([a[:, 0], np.zeros(len(a)), a[:, 1]])
        lp = log_softmax(logits)
        pred = lp.argmax(axis=1).astype(np.int8)
        return Forecast(pred=pred, log_proba=lp, logits=logits.astype(np.float32), ts=ts)
