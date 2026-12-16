"""Scores on the scale of their own past and the clusters on it (ADR 0007)."""

import numpy as np
import pytest

from hft.eval import relative
from hft.eval.compare import pooled
from hft.eval.relative import Events, cluster_report, parts, standardise, strongest
from hft.sections.evaluation import ClusterRule
from hft.sections.pilot_horizon import Relative

S = 1_000_000_000
DAY = 86_400 * S
KW = {"block_days": 1, "confidence": 0.95, "samples": 300, "seed": 0, "seed_noise": True}
RULE = ClusterRule(
    scales_s=(50,),
    primary_scale_s=50,
    vote_min=0.2,
    open_agree=0.6,
    open_oppose=0.2,
    close_agree=0.4,
    close_oppose=0.4,
    episode_gap_s=60,
)
REL = Relative(history_days=2, vote_min=1.0, clip=5.0)


def grid(days, n=300):
    return (np.arange(days)[:, None] * DAY + np.arange(n) * 10 * S).ravel()


def report(zs, ts, bps, **kw):
    kw = {"seed_noise": len(zs) > 1} | kw
    return cluster_report(
        zs, ts, bps, RULE, REL, scale_s=50, spacing_s=10, permutations=99, **(KW | kw)
    )


# --- the scale ------------------------------------------------------------------------------------


def test_the_scale_comes_from_the_previous_days_only():
    ts = grid(5)
    x = np.random.default_rng(0).normal(3, 2, len(ts))
    z = standardise(x, ts, 2)
    assert np.isnan(z[:600]).all() and np.isfinite(z[600:]).all()
    past = x[300:900]
    centre = np.median(past)
    want = (x[900:1200] - centre) / np.median(np.abs(past - centre))
    np.testing.assert_allclose(z[900:1200], want)
    later = x.copy()
    later[900:] *= -50  # neither the same day nor a later one reaches back
    np.testing.assert_array_equal(standardise(later, ts, 2)[:900], z[:900])


def test_a_permanent_lean_is_no_signal():
    ts = grid(4)
    x = 100 + np.random.default_rng(0).normal(0, 1, len(ts))
    z = standardise(x, ts, 2)[600:]
    assert abs((z > 0).mean() - 0.5) < 0.1


def test_a_score_that_is_mostly_one_value_falls_back_and_a_constant_gives_zero():
    ts = grid(3)
    x = np.where(np.arange(len(ts)) % 4 == 0, 1.0, 0.0)
    z = standardise(x, ts, 2)[600:]
    assert set(np.round(np.unique(z), 9)) == {0.0, 4.0}  # the mean absolute deviation is 1/4
    assert (standardise(np.ones(len(ts)), ts, 2)[600:] == 0).all()


def test_the_strongest_points_use_an_earlier_cutoff():
    ts = grid(6, 1000)
    z = standardise(np.random.default_rng(0).normal(size=len(ts)), ts, 2)
    top = strongest(z, ts, 2, 0.05)
    assert not top[:4000].any()  # two days for the scale, two for the cut-off
    assert 0.02 < top[4000:].mean() < 0.08
    louder = z.copy()
    louder[5000:] *= 10  # a loud day is recognised as it comes, not ranked within itself
    assert strongest(louder, ts, 2, 0.05)[5000:].mean() > 0.5


# --- scoring --------------------------------------------------------------------------------------


def test_the_daily_parts_by_hand():
    bps = np.array([2.0, -3.0, 0.0, np.nan, 5.0])
    day = np.array([0, 0, 0, 1, 1])
    e = Events(np.arange(5), np.array([1, 1, -1, 1, -1]))
    np.testing.assert_array_equal(parts(e, bps, day, 2, "gross"), [[-1, -5], [3, 1]])
    np.testing.assert_array_equal(parts(e, bps, day, 2, "hit"), [[1, 0], [2, 1]])


def test_pooled_weighs_days_by_their_events_and_compares_one_baseline_with_every_seed():
    # nine events of 2 on one day, one of 12 on the next: 3 an event, but 7 a day
    total, count = np.array([[18.0, 12.0] * 5] * 2), np.array([[9, 1] * 5] * 2)
    one = (np.array([[0.0, 0.0] * 5]), np.array([[1, 1] * 5]))
    r = pooled((total, count), one, **KW)
    assert r["value"] == 3 and r["by_seed"] == [3, 3] and r["verdict"] == "first better"
    assert pooled(one, (total, count), **KW)["verdict"] == "second better"
    none = pooled((total, count), (np.zeros((1, 10)), np.zeros((1, 10))), **KW)
    assert none["value"] is None and none["verdict"] == "inconclusive"


def test_seeds_that_disagree_give_no_verdict():
    count = np.ones((2, 20))
    r = pooled((np.stack([np.full(20, 3.0), np.full(20, -0.1)]), count), **KW)
    assert r["interval"][0] > 0 and r["verdict"] == "inconclusive"


def test_one_seed_of_a_network_gives_no_verdict_but_a_signal_without_seeds_does():
    part = (np.full((1, 20), 3.0), np.ones((1, 20)))
    assert pooled(part, **KW)["verdict"] == "inconclusive"
    assert pooled(part, **(KW | {"seed_noise": False}))["verdict"] == "first better"


# --- clusters on planted series -------------------------------------------------------------------


def planted(days=14, n=600, informed=True, seed=0):
    """Blocks of 30 points leaning to one side, with noise and dissent inside; `bps` follows the
    side only if `informed`."""
    rng = np.random.default_rng(seed)
    ts = grid(days, n)
    side = np.repeat(rng.choice([-1, 1], len(ts) // 30), 30)
    lean = np.repeat(rng.random(len(ts) // 30) < 0.5, 30)
    z = np.where(lean, 2.0 * side, 0.0) + rng.normal(0, 0.9, len(ts))
    z[ts // DAY < 2] = np.nan
    truth = side if informed else np.repeat(rng.choice([-1, 1], len(ts) // 30), 30)
    return ts, z, np.where(lean, 4.0 * truth, 0) + rng.normal(0, 2, len(ts))


def test_informed_clusters_are_right_and_beat_isolated_votes_and_the_null():
    ts, z, bps = planted()
    r = report([z], ts, bps)
    assert r["clusters_per_day"] > 3 and r["duration_s"]["median"] > 100
    assert r["hit"]["cluster"]["value"] > 0.65  # some open on noise, where nothing moves
    for what in ("hit", "gross"):
        assert r[what]["cluster_minus_outside"]["verdict"] == "first better"
        assert r[what]["matched"]["value"] > 0
        assert r["null"][what]["p_value"] == pytest.approx(0.01)
    assert r["agreement_weighted_excess"] > 2


def test_consistent_but_uninformed_clusters_are_consistent_and_not_right():
    got, agreement = [], report([planted()[1]], *planted()[::2])["agreement_at_opening"]
    for seed in range(12):
        ts, z, bps = planted(informed=False, seed=seed)
        got.append(report([z], ts, bps))
        assert got[-1]["agreement_at_opening"] == pytest.approx(agreement, abs=0.1)
    assert np.mean([r["hit"]["cluster"]["value"] for r in got]) == pytest.approx(0.5, abs=0.04)
    assert np.mean([r["hit"]["matched"]["value"] for r in got]) == pytest.approx(0, abs=0.04)
    assert sum(r["null"]["hit"]["p_value"] < 0.05 for r in got) <= 3  # 5 % expected
    assert np.mean([r["agreement_weighted_excess"] for r in got]) == pytest.approx(0, abs=0.4)


def test_the_future_changes_no_earlier_cluster(monkeypatch):
    ts, z, bps = planted()
    seen = []
    real = relative.clusters.find_clusters
    monkeypatch.setattr(
        relative.clusters, "find_clusters", lambda a, rule: seen.append(real(a, rule)) or seen[-1]
    )
    cut = 8 * 600 + 123
    later = z.copy()
    later[cut:] = -5
    report([z], ts, bps)
    report([later], ts, bps)
    a, b = ([x for x in c.open if x < cut] for c in seen)
    assert a == b and len(a) > 5


def test_equal_strength_leaves_no_gain_when_only_strength_counts():
    # the return follows |z| alone: clusters hold the stronger points, matching removes that
    rng = np.random.default_rng(3)
    ts, z, _ = planted(days=30)
    strength = np.nan_to_num(np.clip(z, -5, 5))
    bps = strength + rng.normal(0, 0.5, len(ts))
    r = report([z], ts, bps)["gross"]
    plain = r["cluster_minus_outside"]["value"]
    assert abs(r["matched"]["value"]) < 0.15 < plain


def test_too_few_days_give_an_empty_report_and_no_error():
    ts, z, bps = planted(days=2)
    r = report([z], ts, bps)
    assert r["clusters"] == 0 and r["hit"]["cluster"]["value"] is None
    assert r["null"] == {"gross": None, "hit": None} and r["agreement_weighted_excess"] is None


def two_clusters(second):
    """After two quiet days, one cluster a day: steady and right, then shaky and `second`."""
    ts = grid(4, 60)
    z = np.zeros(len(ts))
    z[:120] = np.nan
    z[130:150] = 2.0  # steady: agreement 1
    z[190:210] = 2.0
    z[191:210:5] = -1.0  # one vote in five against it, before it opens and after
    bps = np.where(ts // DAY == 2, 3.0, second)
    return ts, z, bps


def test_the_more_consistent_cluster_weighs_more():
    ts, z, bps = two_clusters(-3.0)
    r = report([z], ts, bps)
    assert r["clusters"] == 2 and r["gross"]["cluster"]["value"] == 0
    weighted = r["agreement_weighted_excess"] + r["null"]["gross"]["mean"]
    assert weighted > 0.2  # the steady cluster was right, the shaky one wrong


def test_a_vote_against_the_open_cluster_is_neither_inside_nor_outside():
    ts, z, bps = two_clusters(3.0)
    day = (ts // DAY).astype(int)
    seen = {}
    real = relative._matched

    def spy(inside, alone, *rest):
        seen.update(inside=inside, alone=alone)
        return real(inside, alone, *rest)

    relative._matched, keep = spy, relative._matched
    try:
        report([z], ts, bps)
    finally:
        relative._matched = keep
    inside, outside = seen["inside"], seen["alone"]
    assert (inside.side == 1).all() and (z[inside.at] > 0).all()
    against = np.flatnonzero((z == -1) & (day == 3))
    held = against[(against > inside.at[day[inside.at] == 3].min())]
    assert len(held) and not np.isin(held, np.concatenate([inside.at, outside.at])).any()
