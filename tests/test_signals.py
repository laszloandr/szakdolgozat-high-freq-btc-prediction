"""The simple signals: trailing means of the auxiliary features and the logistic regression."""

import numpy as np
import pytest

from hft.models.signals import SINGLE, Logistic, single_signals


def sample(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3)) * [1, 5, 0.1] + [0, 2, 0]
    a = np.column_stack([-1.0 * x[:, 0] - 0.5, np.zeros(n), x[:, 0] + 0.1 * x[:, 1] - 0.5])
    p = np.exp(a) / np.exp(a).sum(axis=1, keepdims=True)
    y = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    return x, y, p


def test_the_regression_recovers_the_probabilities_it_was_drawn_from():
    x, y, p = sample()
    m = Logistic.fit(x, y)
    f = m.predict(x)
    assert np.abs(np.exp(f.log_proba) - p).max() < 0.05
    # at the optimum the mean predicted probabilities are the class frequencies
    np.testing.assert_allclose(np.exp(f.log_proba).mean(axis=0), np.bincount(y) / len(y), atol=1e-6)
    assert np.array_equal(f.pred, f.log_proba.argmax(axis=1))


def test_the_fit_does_not_depend_on_units_or_order():
    x, y, _ = sample(4000)
    a = Logistic.fit(x, y).predict(x).log_proba
    order = np.random.default_rng(1).permutation(len(x))
    b = Logistic.fit(x[order] * [1e-6, 1e3, 1] + 7, y[order]).predict(x * [1e-6, 1e3, 1] + 7)
    np.testing.assert_allclose(a, b.log_proba, atol=1e-5)


def test_separable_constant_and_repeated_columns_still_fit():
    y = np.repeat([0, 1, 2], 50)
    x = np.column_stack([y - 1.0, y - 1.0, np.full(150, 3.0)])
    assert (Logistic.fit(x, y).predict(x).pred == y).all()


@pytest.mark.parametrize("bad", ["class", "nan", "length"])
def test_an_unusable_sample_is_refused(bad):
    x, y, _ = sample(100)
    if bad == "class":
        y = np.minimum(y, 1)
    if bad == "nan":
        x[3, 1] = np.nan
    with pytest.raises(ValueError, match="fit needs"):
        Logistic.fit(x, y[:-1] if bad == "length" else y)


def test_imbalances_are_taken_now_and_flows_over_the_trailing_time():
    aux = ("mid_return", "obi_l1", "obi_l10", "net_ofi", "absolute_ofi_sum", "net_ofi_deep")
    last, flow = np.arange(6.0)[None], 10 + np.arange(6.0)[None]
    got = {k: float(v[0]) for k, v in single_signals(last, flow, aux).items()}
    assert tuple(got) == SINGLE
    assert got == {"obi_l1": 1, "obi_l10": 2, "net_ofi": 13, "net_ofi_deep": 15}
