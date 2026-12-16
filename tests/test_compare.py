"""Paired comparison over days (ADR 0006 A6)."""

import numpy as np
import pytest

from hft.eval.compare import block_interval, contrast, seed_interval, t_quantile

KW = {"block_days": 5, "confidence": 0.95, "samples": 2000, "seed": 0}
PAIR = KW | {"lower_is_better": True, "seed_noise": True}


def test_the_interval_covers_the_mean_and_narrows_with_more_days():
    rng = np.random.default_rng(0)
    short, long = rng.normal(1, 1, 40), rng.normal(1, 1, 400)
    a, b = block_interval(short, **KW), block_interval(long, **KW)
    assert a[0] < short.mean() < a[1]
    assert b[1] - b[0] < a[1] - a[0]


def test_blocks_widen_the_interval_of_dependent_days():
    rng = np.random.default_rng(0)
    x = np.repeat(rng.normal(0, 1, 30), 5)
    width = lambda b: np.diff(block_interval(x, **(KW | {"block_days": b})))[0]  # noqa: E731
    assert width(5) > 1.5 * width(1)


def test_too_few_days_give_no_interval():
    assert block_interval(np.ones(9), **KW) is None


def days(offset, seeds=3, n=60, noise=0.01):
    rng = np.random.default_rng(0)
    return {s: {d: offset + rng.normal(0, noise) for d in range(n)} for s in range(seeds)}


def test_a_contrast_needs_every_seed_and_the_interval():
    zero = days(0.0)
    c = contrast(days(-0.1), zero, **PAIR)
    assert c["verdict"] == "first better" and c["difference"] == pytest.approx(-0.1, abs=0.01)
    assert contrast(days(0.1), zero, **PAIR)["verdict"] == "second better"
    mixed = days(-0.3)
    mixed[2] = {d: 0.05 for d in range(60)}  # one seed points the other way
    assert contrast(mixed, zero, **PAIR)["verdict"] == "inconclusive"
    assert contrast(days(0.0), zero, **PAIR)["verdict"] == "inconclusive"


def test_t_quantiles_match_the_tables():
    for df, want in ((1, 12.706), (2, 4.303), (4, 2.776), (30, 2.042)):
        assert t_quantile(0.975, df) == pytest.approx(want, abs=2e-3)


def test_the_seed_interval_by_hand():
    half = 4.303 / 3**0.5
    assert seed_interval(np.array([1.0, 2.0, 3.0]), 0.95) == pytest.approx(
        (2 - half, 2 + half), abs=1e-3
    )
    assert seed_interval(np.array([1.0]), 0.95) is None


def test_seed_noise_alone_rarely_gives_a_verdict():
    # no true difference: each seed shifts every day by its own chance amount
    def rate(seed_noise):
        rng, hits = np.random.default_rng(0), 0
        for _ in range(300):
            a = {s: dict(enumerate(rng.normal(0, 1) + rng.normal(0, 1, 60))) for s in range(3)}
            b = {s: dict.fromkeys(range(60), 0.0) for s in range(3)}
            c = contrast(a, b, **(PAIR | {"samples": 200, "seed_noise": seed_noise}))
            hits += c["verdict"] != "inconclusive"
        return hits / 300

    assert rate(True) < 0.08 < rate(False)


def test_a_block_is_a_run_of_neighbouring_days():
    # alternating days cancel inside a block of two, so its interval collapses to zero
    x = np.tile([1.0, -1.0], 30)
    assert block_interval(x, **(KW | {"block_days": 2})) == (0, 0)


def test_a_contrast_refuses_unpaired_days():
    b = days(0.0)
    del b[1][7]
    with pytest.raises(ValueError, match="day"):
        contrast(days(0.0), b, **PAIR)
