"""The point metrics of evaluation-protocol.md. Classes: DOWN 0, FLAT 1, UP 2."""

from typing import Any

import numpy as np

from hft.labels.forward import DOWN, UP

CLASSES = ("DOWN", "FLAT", "UP")


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Counts by true class (rows) and predicted class (columns)."""
    y, pred = np.asarray(y, np.int64), np.asarray(pred, np.int64)
    if len(y) and y.min() < 0:
        raise ValueError("a point without a label cannot be scored")
    return np.bincount(3 * y + pred, minlength=9).reshape(3, 3)


def scores(cm: np.ndarray) -> dict[str, Any]:
    """Per-class precision, recall and F1 (0 where undefined), their summaries, and MCC."""
    cm = cm.astype(np.float64)
    hit, true, said, n = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0), cm.sum()

    def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.divide(a, b, out=np.zeros(3), where=b > 0)

    f1 = ratio(2 * hit, true + said)
    spread = (n**2 - (said**2).sum()) * (n**2 - (true**2).sum())
    return {
        "precision": dict(zip(CLASSES, ratio(hit, said).tolist(), strict=True)),
        "recall": dict(zip(CLASSES, ratio(hit, true).tolist(), strict=True)),
        "f1": dict(zip(CLASSES, f1.tolist(), strict=True)),
        "macro_f1": float(f1.mean()),
        "directional_f1": float((f1[DOWN] + f1[UP]) / 2),
        "mcc": float((hit.sum() * n - (said * true).sum()) / np.sqrt(spread))
        if spread > 0
        else 0.0,
    }


def log_loss(y: np.ndarray, log_proba: np.ndarray) -> np.ndarray:
    """Per point, the negative log probability given to what happened."""
    return -np.asarray(log_proba)[np.arange(len(y)), np.asarray(y, np.int64)]


def auc(score: np.ndarray, positive: np.ndarray) -> float | None:
    """The probability that a random positive scores above a random negative (a tie counts half);
    None without both kinds."""
    positive = np.asarray(positive, bool)
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if not n_pos or not n_neg:
        return None
    _, at, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = np.cumsum(count) - (count - 1) / 2  # the mean rank of each distinct score
    return float((rank[at][positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def calibration(p: np.ndarray, hit: np.ndarray, bins: int) -> dict[str, Any]:
    """Reliability table over equal-width bins of `p` and the expected calibration error."""
    p, hit = np.asarray(p, np.float64), np.asarray(hit, np.float64)
    at = np.minimum((p * bins).astype(np.int64), bins - 1)
    n = np.bincount(at, minlength=bins)
    mean_p = np.divide(np.bincount(at, p, bins), n, out=np.zeros(bins), where=n > 0)
    rate = np.divide(np.bincount(at, hit, bins), n, out=np.zeros(bins), where=n > 0)
    return {
        "ece": float((n * np.abs(mean_p - rate)).sum() / n.sum()),
        "bins": [
            {
                "from": i / bins,
                "to": (i + 1) / bins,
                "count": int(n[i]),
                "mean_probability": float(mean_p[i]) if n[i] else None,
                "observed": float(rate[i]) if n[i] else None,
            }
            for i in range(bins)
        ],
    }


def per_day(values: np.ndarray, day: np.ndarray) -> dict[int, float]:
    """The mean of a per-point value on each day."""
    days, at = np.unique(day, return_inverse=True)
    mean = np.bincount(at, weights=values) / np.bincount(at)
    return dict(zip(days.tolist(), mean.tolist(), strict=True))
