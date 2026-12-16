"""Asymmetric utility and selective prediction (ADR 0006 A7)."""

import numpy as np
import pytest
from pydantic import ValidationError

from hft.eval.selective import (
    coverage_curve,
    decide,
    precision_at_count,
    signal_metrics,
    utility_matrix,
)
from hft.sections.evaluation import Utility

U = Utility(correct=1, missed=-0.1, false_signal=-1.3, opposite=-3.6)


def test_the_matrix_by_true_class_and_decision():
    assert utility_matrix(U).tolist() == [[1, -0.1, -3.6], [-1.3, 0, -1.3], [-3.6, -0.1, 1]]


@pytest.mark.parametrize(
    "bad",
    [
        {"correct": 0},
        {"missed": 0.1},
        {"false_signal": 0.1},
        {"missed": -2},  # missing a move may not cost more than a false signal
        {"opposite": -1},  # the opposite direction must cost at least a signal on FLAT
    ],
)
def test_a_matrix_that_breaks_the_required_order_is_refused(bad):
    with pytest.raises(ValidationError):
        Utility.model_validate(U.model_dump() | bad)


def test_the_decision_maximises_the_expected_utility():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], 5000)
    up = 1.1 * p[:, 2] - 1.3 * p[:, 1] - 3.5 * p[:, 0]
    down = 1.1 * p[:, 0] - 1.3 * p[:, 1] - 3.5 * p[:, 2]
    want = np.where(up > 0, 2, np.where(down > 0, 0, 1))
    assert np.array_equal(decide(p, U), want)
    assert set(want.tolist()) == {0, 1, 2}


def test_a_likely_but_not_likely_enough_direction_stays_flat():
    assert decide(np.array([[0.0, 0.46, 0.54], [0.0, 0.45, 0.55]]), U).tolist() == [1, 2]


def test_signal_metrics_count_each_kind_of_error():
    y = np.array([2, 2, 1, 0, 1, 0])
    a = np.array([2, 1, 2, 2, 1, 0])
    move = np.array([30.0, 25.0, 5.0, -40.0, 0.0, -30.0])
    m = signal_metrics(y, a, move, U, cost_bps=20)
    assert m["signals"] == 4 and m["coverage"] == pytest.approx(4 / 6)
    assert m["precision"] == 0.5 and m["opposite_rate"] == 0.25 and m["flat_rate"] == 0.25
    assert m["hit_rate"] == pytest.approx(2 / 3)  # among the signals followed by a move
    assert m["utility"] == pytest.approx((1 - 0.1 - 1.3 - 3.6 + 0 + 1) / 6)
    assert m["trade_utility"] == pytest.approx((1 - 1.3 - 3.6 + 1) / 6)
    assert m["net_bps_per_signal"] == pytest.approx((30 + 5 - 40 + 30) / 4 - 20)


def test_always_flat_earns_nothing_and_has_no_precision():
    y = np.array([2, 1, 1, 0])
    m = signal_metrics(y, np.ones(4, int), np.zeros(4), U, cost_bps=20)
    assert m["trade_utility"] == 0 and m["utility"] < 0
    assert m["signals"] == 0 and m["precision"] is None and m["net_bps_per_signal"] is None


def test_the_coverage_curve_takes_the_most_confident_points():
    p = np.array([[0.1, 0.1, 0.8], [0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.05, 0.9, 0.05]])
    y = np.array([2, 2, 1, 1])
    half, every = coverage_curve(y, p, np.zeros(4), (0.5, 1.0), U, cost_bps=20)
    assert half["signals"] == 2 and half["precision"] == 0.5 and half["opposite_rate"] == 0.5
    assert half["confidence_min"] == pytest.approx(0.6)
    assert every["signals"] == 4


def test_precision_of_a_rule_s_strongest_points():
    score = np.array([-3.0, 2.0, 1.0, 0.0])  # the sign is the side, the size the strength
    y = np.array([0, 0, 2, 1])
    assert precision_at_count(score, y, 1) == 1
    assert precision_at_count(score, y, 2) == 0.5
    assert precision_at_count(score, y, 4) == pytest.approx(2 / 3)  # 0 has no side
    assert precision_at_count(score, y, 0) is None
