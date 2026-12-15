"""Point metrics on hand-checkable cases (evaluation-protocol.md "Metrics")."""

import numpy as np
import pytest

from hft.eval.metrics import auc, calibration, confusion, log_loss, per_day, scores

Y = np.array([2, 2, 2, 0, 0, 1, 1, 1, 1, 1])
P = np.array([2, 2, 1, 0, 2, 1, 1, 1, 0, 1])


def test_scores_of_a_small_confusion_matrix():
    cm = confusion(Y, P)
    assert cm.tolist() == [[1, 0, 1], [1, 4, 0], [0, 1, 2]]  # rows: true, columns: predicted
    s = scores(cm)
    assert s["precision"] == pytest.approx({"DOWN": 1 / 2, "FLAT": 4 / 5, "UP": 2 / 3})
    assert s["recall"] == pytest.approx({"DOWN": 1 / 2, "FLAT": 4 / 5, "UP": 2 / 3})
    assert s["directional_f1"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert s["macro_f1"] == pytest.approx((1 / 2 + 4 / 5 + 2 / 3) / 3)
    # Gorodkin's R_K: (c s - sum p t) / sqrt((s^2 - sum p^2)(s^2 - sum t^2))
    assert s["mcc"] == pytest.approx((7 * 10 - 38) / np.sqrt((100 - 38) * (100 - 38)))


def test_always_flat_scores_zero_on_the_directional_metrics():
    s = scores(confusion(Y, np.ones_like(Y)))
    assert s["directional_f1"] == 0 and s["mcc"] == 0
    assert s["recall"]["FLAT"] == 1


def test_unlabelled_points_are_refused():
    with pytest.raises(ValueError, match="label"):
        confusion(np.array([1, -1]), np.array([1, 1]))


def test_log_loss_is_the_mean_negative_log_probability_of_the_truth():
    lp = np.log(np.array([[0.2, 0.5, 0.3], [0.1, 0.1, 0.8]]))
    np.testing.assert_allclose(log_loss(np.array([1, 0]), lp), -np.log([0.5, 0.1]))


def test_auc_counts_ties_as_half():
    assert auc(np.array([0.1, 0.4, 0.4, 0.9]), np.array([False, False, True, True])) == 0.875
    assert auc(np.array([1.0, 2.0]), np.array([True, True])) is None


def test_calibration_of_perfect_and_of_overconfident_probabilities():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    hit = rng.uniform(0, 1, len(p)) < p
    good = calibration(p, hit, bins=10)
    assert good["ece"] < 0.01 and sum(b["count"] for b in good["bins"]) == len(p)
    bad = calibration(np.full(1000, 0.9), np.arange(1000) < 600, bins=10)
    assert bad["ece"] == pytest.approx(0.3)
    assert calibration(np.array([1.0]), np.array([True]), bins=10)["bins"][-1]["count"] == 1


def test_per_day_values_are_means_over_each_day():
    day = np.array([3, 3, 5])
    assert per_day(np.array([1.0, 3.0, 7.0]), day) == {3: 2.0, 5: 7.0}
