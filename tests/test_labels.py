"""Labels from the raw mid over a time horizon (hft.labels.forward; ADR 0003 B1, B2, C7; D2)."""

import numpy as np
import pytest

from hft.labels.forward import DOWN, FLAT, NO_LABEL, UP, forward_change, horizon_steps, labels

# mid2 = ask_0 + bid_0 in ticks (twice the mid); 1,200,001 half-ticks is a mid of 60,000.05 $.
M = 1_200_001


def ints(*values):
    return np.array(values, np.int64)


def blocks(*values):
    return np.array(values, np.int32)


def test_horizon_is_a_duration_converted_to_grid_steps():
    assert horizon_steps(5, 200) == 25
    assert horizon_steps(900, 200) == 4500
    assert horizon_steps(0.4, 200) == 2


@pytest.mark.parametrize("horizon_s", [0, -1, 0.1, 0.3])
def test_horizon_must_be_a_positive_multiple_of_the_grid(horizon_s):
    with pytest.raises(ValueError, match="horizon"):
        horizon_steps(horizon_s, 200)


def test_class_just_above_and_just_below_the_threshold():
    # θ = 1 bps of mid2 = 1,200,001 is 120.0001 half-ticks: +121 is UP, +120 is FLAT
    mid2 = ints(M, M + 121, M, M + 120, M, M - 121, M, M - 120)
    y = labels(mid2, blocks(*[0] * 8), 1, 1.0)
    assert y[[0, 2, 4, 6]].tolist() == [UP, FLAT, DOWN, FLAT]


def test_return_exactly_at_the_threshold_is_flat():
    # mid2 2,000,000 and θ = 1 bps: a change of exactly 200 half-ticks is |r| = θ
    mid2 = ints(2_000_000, 2_000_200, 2_000_000, 1_999_800)
    y = labels(mid2, blocks(0, 0, 0, 0), 1, 1.0)
    assert y[0] == FLAT and y[2] == FLAT


def test_zero_threshold_makes_only_an_exact_zero_flat():
    mid2 = ints(M, M, M + 1, M)
    y = labels(mid2, blocks(0, 0, 0, 0), 1, 0.0)
    assert y[:3].tolist() == [FLAT, UP, DOWN]


def test_encoding_and_dtype():
    assert (DOWN, FLAT, UP, NO_LABEL) == (0, 1, 2, -1)
    y = labels(ints(M, M), blocks(0, 0), 1, 1.0)
    assert y.dtype == np.int8


def test_horizon_past_the_end_of_the_day_has_no_label():
    y = labels(ints(M, M, M, M), blocks(0, 0, 0, 0), 2, 1.0)
    assert y.tolist() == [FLAT, FLAT, NO_LABEL, NO_LABEL]


def test_horizon_across_a_gap_or_a_new_block_has_no_label():
    # block 0 at 0-2, unusable gap at 3-4, block 1 from 5 (its first point is -1 by the edge rule)
    b = blocks(0, 0, 0, -1, -1, -1, 1, 1)
    y = labels(ints(*[M] * 8), b, 2, 1.0)
    assert y.tolist() == [
        FLAT,
        NO_LABEL,
        NO_LABEL,
        NO_LABEL,
        NO_LABEL,
        NO_LABEL,
        NO_LABEL,
        NO_LABEL,
    ]


def test_a_block_id_that_reappears_after_a_break_is_not_continuous():
    # the same id on both sides of an unusable point is still two separate runs
    b = blocks(0, 0, -1, 0, 0)
    y = labels(ints(*[M] * 5), b, 2, 1.0)
    assert (y == NO_LABEL).all()
    y1 = labels(ints(*[M] * 5), b, 1, 1.0)
    assert y1.tolist() == [FLAT, NO_LABEL, NO_LABEL, FLAT, NO_LABEL]


def test_unusable_decision_point_has_no_label():
    y = labels(ints(M, M, M), blocks(-1, 0, 0), 1, 1.0)
    assert y[0] == NO_LABEL and y[1] == FLAT


def test_prices_after_the_horizon_do_not_change_the_label():
    rng = np.random.default_rng(0)
    mid2 = M + rng.integers(-500, 501, 200)
    b = blocks(*[0] * 200)
    y = labels(mid2, b, 10, 1.0)
    t = 50
    changed = mid2.copy()
    changed[t + 11 :] += 10_000
    assert labels(changed, b, 10, 1.0)[t] == y[t]
    assert (labels(changed, b, 10, 1.0)[: t + 1] == y[: t + 1]).all()


def test_forward_change_is_exact_in_half_ticks():
    d, valid = forward_change(ints(M, M + 3, M - 2), blocks(0, 0, 0), 1)
    assert d.dtype == np.int64
    assert d[:2].tolist() == [3, -5] and valid.tolist() == [True, True, False]


@pytest.mark.parametrize("bad", ["mid", "block"])
def test_float_input_is_refused(bad):
    mid2, b = ints(M, M), blocks(0, 0)
    if bad == "mid":
        mid2 = mid2.astype(np.float64)  # for example a normalised price column
    else:
        b = b.astype(np.float32)
    with pytest.raises(TypeError):
        labels(mid2, b, 1, 1.0)


def test_classify_refuses_float_input():
    from hft.labels.forward import classify

    with pytest.raises(TypeError):
        classify(np.array([1.0]), ints(M), np.array([True]), 1.0)


def test_negative_threshold_is_refused():
    with pytest.raises(ValueError, match="threshold"):
        labels(ints(M, M), blocks(0, 0), 1, -1.0)


def test_labels_are_identical_for_caches_that_differ_outside_the_level_0_prices():
    # D2 acceptance: the label reads only the integer level-0 ticks and the block ids, so caches
    # whose sizes or flow columns differ (as two normalisations of the inputs would) give one label
    from hft.labels.stage import day_labels

    rng = np.random.default_rng(1)
    n = 100
    price = np.empty((n, 20), np.int32)
    price[:, 1] = 600_000 + np.cumsum(rng.integers(-1, 2, n))
    price[:, 0] = price[:, 1] + 1
    for k in range(1, 10):
        price[:, 2 * k] = price[:, 0] + k
        price[:, 2 * k + 1] = price[:, 1] - k
    base = {"price": price, "block": blocks(*[0] * n)}
    a = dict(base, size=rng.uniform(0, 5, (n, 20)).astype(np.float32), net_ofi=np.zeros(n))
    b = dict(base, size=np.log1p(a["size"]), net_ofi=rng.normal(size=n))
    assert np.array_equal(day_labels(a, 5, 0.5), day_labels(b, 5, 0.5))
    assert (day_labels(a, 5, 0.5) != NO_LABEL).sum() == n - 5
