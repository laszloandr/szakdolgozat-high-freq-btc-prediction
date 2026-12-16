"""The four baselines on hand-checkable cases (evaluation-protocol.md, ADR 0006 A4)."""

import numpy as np
import pytest

from hft.datasets.windows import PointState
from hft.models.baselines import ImbalanceL1, Majority, Persistence, Stratified, best_cutoffs


def state(**kw):
    n = len(next(iter(kw.values())))
    base = {
        "ts": np.arange(n),
        "mid2": np.full(n, 1_000_000),
        "past_change": np.zeros(n, np.int64),
        "past_mid2": np.full(n, 1_000_000),
        "has_past": np.ones(n, bool),
        "obi_l1": np.zeros(n),
        "block": np.zeros(n, np.int32),
    }
    return PointState(**(base | {k: np.asarray(v) for k, v in kw.items()}))


def test_majority_predicts_the_most_frequent_class_with_the_train_frequencies():
    f = Majority.fit(np.array([10, 80, 10]))
    out = f.predict(state(obi_l1=[0.0, 0.5]))
    assert out.pred.tolist() == [1, 1]
    np.testing.assert_allclose(np.exp(out.log_proba), [[0.1, 0.8, 0.1]] * 2)


def test_stratified_draws_the_train_frequencies_reproducibly():
    f = Stratified.fit(np.array([10, 80, 10]), seed=3)
    s = state(obi_l1=np.zeros(20_000))
    a, b = f.predict(s).pred, f.predict(s).pred
    assert np.array_equal(a, b)
    np.testing.assert_allclose(np.bincount(a) / len(a), [0.1, 0.8, 0.1], atol=0.01)
    assert not np.array_equal(a, Stratified.fit(np.array([10, 80, 10]), seed=4).predict(s).pred)


def test_persistence_repeats_the_class_of_the_past_return_and_says_flat_without_one():
    # threshold 20 bps of 1,000,000 half-ticks = 2,000; exactly the threshold is FLAT
    s = state(
        past_change=[2001, 2000, -2001, 5000], has_past=[True, True, True, False], mid2=[1] * 4
    )
    out = Persistence(threshold_bps=20).predict(s)
    assert out.pred.tolist() == [2, 1, 0, 1]
    assert out.log_proba is None


def test_imbalance_uses_its_two_cutoffs():
    out = ImbalanceL1(down=-0.5, up=0.25).predict(state(obi_l1=[-0.5, -0.4, 0.0, 0.25, 1.0]))
    assert out.pred.tolist() == [0, 1, 1, 2, 2]


def test_the_cutoffs_maximise_directional_f1_among_all_ordered_pairs():
    rng = np.random.default_rng(0)
    x = rng.integers(-5, 6, 120) / 5
    y = np.clip(np.round(x + rng.normal(0, 0.8, 120)), -1, 1).astype(int) + 1

    def score(down, up):
        pred = np.where(x >= up, 2, np.where(x <= down, 0, 1))
        f = [
            2 * ((pred == c) & (y == c)).sum() / ((pred == c).sum() + (y == c).sum())
            for c in (0, 2)
        ]
        return np.mean(f)

    values = np.unique(x)
    brute = max(score(a, b) for a in values for b in values if a < b)
    down, up = best_cutoffs(x, y)
    assert down < up and score(down, up) == pytest.approx(brute)


def test_a_constant_imbalance_has_no_cutoffs():
    with pytest.raises(ValueError, match="distinct"):
        best_cutoffs(np.zeros(5), np.array([0, 1, 2, 1, 1]))
