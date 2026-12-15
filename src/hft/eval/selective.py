"""Asymmetric utility and selective prediction (ADR 0006 A7).

A directional signal is an action, FLAT is not. Each decision gets a value by what happened: a
correct signal gains, a missed move costs little, a signal on FLAT more, the opposite direction
most. Models are trained with plain cross-entropy; the asymmetry enters here, through the decision
that maximises the expected utility of the predicted probabilities.

`trade_utility` leaves out the cost of missed moves: it is exactly 0 for a model that only says
FLAT, so it is positive only if the signals themselves earn something.
"""

from typing import Any

import numpy as np

from hft.labels.forward import DOWN, FLAT, UP
from hft.sections.evaluation import Utility


def utility_matrix(u: Utility) -> np.ndarray:
    """Value by true class (rows) and decision (columns)."""
    return np.array(
        [
            [u.correct, u.missed, u.opposite],
            [u.false_signal, 0.0, u.false_signal],
            [u.opposite, u.missed, u.correct],
        ]
    )


def decide(proba: np.ndarray, u: Utility) -> np.ndarray:
    """The decision with the highest expected utility; FLAT unless a direction is better."""
    expected = np.asarray(proba, np.float64) @ utility_matrix(u)
    gain_down = expected[:, DOWN] - expected[:, FLAT]
    gain_up = expected[:, UP] - expected[:, FLAT]
    out = np.full(len(expected), FLAT, np.int8)
    out[(gain_down > 0) & (gain_down > gain_up)] = DOWN
    out[(gain_up > 0) & (gain_up >= gain_down)] = UP
    return out


def signal_metrics(
    y: np.ndarray, action: np.ndarray, move_bps: np.ndarray, u: Utility, *, cost_bps: float
) -> dict[str, Any]:
    """What the directional signals among `action` were worth. `move_bps`: the realised return."""
    y, action = np.asarray(y, np.int64), np.asarray(action, np.int64)
    value = utility_matrix(u)[y, action]
    signal = action != FLAT
    n, k = len(y), int(signal.sum())
    right = int((signal & (action == y)).sum())
    opposite = int((signal & (y != FLAT) & (action != y)).sum())
    side = action - FLAT
    moved = right + opposite
    return {
        "points": n,
        "signals": k,
        "coverage": k / n if n else 0.0,
        "precision": right / k if k else None,
        "opposite_rate": opposite / k if k else None,
        "flat_rate": (k - moved) / k if k else None,
        # the direction alone: among the signals that were followed by a move either way
        "hit_rate": right / moved if moved else None,
        "utility": float(value.mean()) if n else 0.0,
        "trade_utility": float(value[signal].sum() / n) if n else 0.0,
        "utility_per_signal": float(value[signal].mean()) if k else None,
        "net_bps_per_signal": float((side * move_bps)[signal].mean() - cost_bps) if k else None,
    }


def precision_at_count(score: np.ndarray, y: np.ndarray, count: int) -> float | None:
    """The precision of a signed score's `count` strongest points: what a rule without
    probabilities achieves when it speaks as rarely as a model does."""
    top = np.argsort(-np.abs(score), kind="stable")[:count]
    side = np.sign(score[top]).astype(np.int64)
    spoken = side != 0
    if not spoken.any():
        return None
    return float((np.asarray(y, np.int64)[top][spoken] - FLAT == side[spoken]).mean())


def coverage_curve(
    y: np.ndarray,
    proba: np.ndarray,
    move_bps: np.ndarray,
    levels: tuple[float, ...],
    u: Utility,
    *,
    cost_bps: float,
) -> list[dict[str, Any]]:
    """The signal metrics when the most confident share of points speaks, at each level.

    Confidence is max(P(UP), P(DOWN)). The share needs every point of the period, so this compares
    models and is no rule to trade by."""
    proba = np.asarray(proba, np.float64)
    confidence = np.maximum(proba[:, UP], proba[:, DOWN])
    side = np.where(proba[:, UP] >= proba[:, DOWN], UP, DOWN)
    order = np.argsort(-confidence, kind="stable")
    out = []
    for level in levels:
        top = order[: max(1, int(np.ceil(level * len(order))))]
        action = np.full(len(y), FLAT)
        action[top] = side[top]
        m = signal_metrics(y, action, move_bps, u, cost_bps=cost_bps)
        out.append({"level": level, "confidence_min": float(confidence[top[-1]])} | m)
    return out
