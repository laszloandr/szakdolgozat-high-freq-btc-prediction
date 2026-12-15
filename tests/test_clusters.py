"""Causal aggregation of predictions and directional clusters (ADR 0006 A8)."""

import numpy as np
import pytest
from pydantic import ValidationError

from hft.eval.clusters import (
    aggregate,
    cluster_metrics,
    episodes,
    find_clusters,
    shuffled_days_null,
)
from hft.sections.evaluation import ClusterRule, Utility

S = 1_000_000_000
DAY = 86_400 * S
U = Utility(correct=1, missed=-0.1, false_signal=-1.3, opposite=-3.6)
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


def votes(text, confidence=0.5):
    """`U`, `D`, `.` as probabilities of UP and DOWN at points 10 s apart."""
    up = np.array([{"U": 0.2 + confidence, "D": 0.2, ".": 0.2}[c] for c in text])
    down = np.array([{"D": 0.2 + confidence, "U": 0.2, ".": 0.2}[c] for c in text])
    return np.arange(len(text), dtype=np.int64) * 10 * S, up, down


def clusters(text, **kw):
    ts, up, down = votes(text, **kw)
    r = aggregate(ts, up, down, spacing_s=10, scale_s=50, vote_min=RULE.vote_min)
    return ts, r, find_clusters(r, RULE)


@pytest.mark.parametrize(
    "bad",
    [
        {"scales_s": (60, 60)},
        {"primary_scale_s": 300},
        {"close_agree": 0.7},  # closing must be easier to survive than opening
        {"close_oppose": 0.1},
        {"open_agree": 0.4, "close_agree": 0.4},  # below half both sides could agree
    ],
)
def test_inconsistent_rules_are_refused(bad):
    with pytest.raises(ValidationError):
        ClusterRule.model_validate(RULE.model_dump() | bad)


def test_the_rolling_quantities_by_hand():
    ts, up, down = votes("UU.DU")
    r = aggregate(ts, up, down, spacing_s=10, scale_s=50, vote_min=0.2)
    assert r.defined.tolist() == [False] * 4 + [True]
    assert r.mean[4] == pytest.approx((3 - 1) * 0.5 / 5)
    assert r.agreement[4] == pytest.approx((3 - 1) / 4)  # FLAT carries no weight
    assert (r.up[4], r.down[4]) == (pytest.approx(0.6), pytest.approx(0.2))


def test_only_the_past_enters_the_aggregate_and_the_clusters():
    rng = np.random.default_rng(0)
    text = "".join(rng.choice(list("UD.U"), 400))
    cut = 200
    _, a, ca = clusters(text)
    _, b, cb = clusters(text[:cut] + "D" * (400 - cut))
    for f in ("mean", "agreement", "up", "down", "defined"):
        assert np.array_equal(getattr(a, f)[:cut], getattr(b, f)[:cut], equal_nan=True)
    early = lambda c: [(o, s) for o, s in zip(c.open, c.side, strict=True) if o < cut]  # noqa: E731
    assert early(ca) == early(cb) and len(early(ca)) > 3


def test_a_gap_or_midnight_resets_the_history():
    ts, up, down = votes("UUUUUUUUUU")
    ts = ts.copy()
    ts[6:] += 10 * S  # one point is missing
    r = aggregate(ts, up, down, spacing_s=10, scale_s=50, vote_min=0.2)
    assert r.defined.tolist() == [False] * 4 + [True, True] + [False] * 4
    late = np.arange(10, dtype=np.int64) * 10 * S + DAY - 50 * S
    r = aggregate(late, up, down, spacing_s=10, scale_s=50, vote_min=0.2)
    assert r.defined.tolist() == [False] * 4 + [True] + [False] * 4 + [True]


def test_a_cluster_survives_flat_and_contradictory_predictions():
    #                  0123456789
    _, _, c = clusters("UUUUU.UUDUUU.UU")
    assert c.open.tolist() == [4] and c.side.tolist() == [1] and c.close.tolist() == [14]


def test_it_opens_when_the_rule_holds_and_closes_when_it_fails():
    # opens at the third vote of five, not where the votes began; closes below 40 % agreement
    _, r, c = clusters("..UUU.......")
    assert c.open.tolist() == [4]
    assert r.up[6] == pytest.approx(0.6) and r.up[7] == pytest.approx(0.4)
    assert c.close.tolist() == [8]


def test_a_reversal_closes_one_cluster_and_opens_the_other():
    _, _, c = clusters("UUUUUDDDDDDD")
    assert c.side.tolist() == [1, -1]
    assert c.close[0] <= c.open[1]
    assert c.cut.tolist() == [False, True]  # the second is still open when the data ends


def test_consistent_but_wrong_is_punished_not_rewarded():
    ts, r, c = clusters("U" * 20)
    move = np.full(20, -40.0)
    right = cluster_metrics(ts, r, c, np.full(20, 2), -move, U, cost_bps=20, gap_s=60, spacing_s=10)
    wrong = cluster_metrics(ts, r, c, np.full(20, 0), move, U, cost_bps=20, gap_s=60, spacing_s=10)
    assert right["clusters"] == wrong["clusters"] == 1  # the same consistency
    assert right["mean_agreement"] == wrong["mean_agreement"] == 1
    assert right["precision"] == 1 and right["utility_per_cluster"] == 1
    assert wrong["precision"] == 0 and wrong["false_signal_rate"] == 1
    assert wrong["utility_per_cluster"] == -3.6
    assert wrong["strength_weighted_utility"] < 0 < right["strength_weighted_utility"]
    assert wrong["net_bps_per_cluster"] == pytest.approx(-60)


def test_a_cluster_counts_once_by_its_label_at_the_opening():
    ts, r, c = clusters("U" * 20)
    y = np.full(20, 1)
    y[4] = 2  # right at the opening, FLAT afterwards: the length earns nothing
    m = cluster_metrics(ts, r, c, y, np.zeros(20), U, cost_bps=20, gap_s=60, spacing_s=10)
    assert m["precision"] == 1 and m["scored"] == 1
    assert m["duration_s"]["median"] == 150
    y[4] = -1
    m = cluster_metrics(ts, r, c, y, np.zeros(20), U, cost_bps=20, gap_s=60, spacing_s=10)
    assert m["clusters"] == 1 and m["scored"] == 0 and m["precision"] is None


def test_a_long_cluster_that_turns_wrong_shows_it_inside():
    # right at its opening, then held for 110 s against the opposite move
    ts, r, c = clusters("U" * 16)
    y = np.full(16, 0)
    y[:5] = 2
    m = cluster_metrics(ts, r, c, y, np.zeros(16), U, cost_bps=20, gap_s=60, spacing_s=10)
    assert m["precision"] == 1
    assert m["inside_precision"] == pytest.approx(1 / 12)
    assert m["inside_opposite_rate"] == pytest.approx(11 / 12)


def test_a_closed_cluster_is_not_held_at_the_point_that_closed_it():
    ts, r, c = clusters("..UUU.......")  # opens at 4, closed by the rule at 8: held 4 to 7
    y = np.ones(12, int)
    y[8] = 2
    m = cluster_metrics(ts, r, c, y, np.zeros(12), U, cost_bps=20, gap_s=60, spacing_s=10)
    assert m["inside_precision"] == 0 and m["time_coverage"] == pytest.approx(4 / 8)
    assert m["episodes"] == 1 and m["episodes_detected"] == 0  # over before the move began


def test_true_episodes_join_short_interruptions_only():
    ts = np.arange(30, dtype=np.int64) * 10 * S
    y = np.ones(30, int)
    y[[2, 3, 8]] = 2  # 50 s apart: one episode
    y[[20, 21]] = 2  # 120 s later: another
    y[[24]] = 0
    start, end, side = episodes(ts, y, spacing_s=10, gap_s=60)
    assert list(zip(start, end, side, strict=True)) == [(2, 8, 1), (20, 21, 1), (24, 24, -1)]


def test_detection_needs_the_right_side_and_measures_the_delay():
    ts, r, c = clusters("U" * 12 + "." * 18)
    y = np.ones(30, int)
    y[2:10] = 2
    y[20:23] = 0
    m = cluster_metrics(ts, r, c, y, np.zeros(30), U, cost_bps=20, gap_s=60, spacing_s=10)
    assert m["episodes"] == 2 and m["episodes_detected"] == 0.5
    assert m["detection_delay_s"]["median"] == 20


def series(days, rng, follow):
    """Days of slow UP / DOWN waves; the predictions follow the labels or an unrelated wave."""
    ts, y, up, down = [], [], [], []
    for d in range(days):
        wave = np.repeat(rng.choice([0, 1, 2], 40), 30)
        seen = wave if follow else np.repeat(rng.choice([0, 1, 2], 40), 30)
        ts.append(d * DAY + np.arange(len(wave), dtype=np.int64) * 10 * S)
        y.append(wave)
        up.append(np.where(seen == 2, 0.8, 0.1))
        down.append(np.where(seen == 0, 0.8, 0.1))
    return (np.concatenate(a) for a in (ts, y, up, down))


@pytest.mark.parametrize("follow", [True, False])
def test_the_shuffled_days_null_separates_skill_from_persistence(follow):
    ts, y, up, down = series(20, np.random.default_rng(1), follow)
    r = aggregate(ts, up, down, spacing_s=10, scale_s=50, vote_min=0.2)
    c = find_clusters(r, RULE)
    out = shuffled_days_null(ts, y, c, U, spacing_s=10, gap_s=60, permutations=200, seed=0)
    assert len(c.open) > 100  # persistent either way
    assert (out["precision"]["p_value"] < 0.05) is follow
    assert (out["utility"]["p_value"] < 0.05) is follow


def test_knowing_only_the_busy_days_beats_precision_but_not_the_hit_rate():
    # signals on busy days with a coin-flip side: no directional skill
    rng, ts, y, up, down = np.random.default_rng(3), [], [], [], []
    for d in range(40):
        busy = d % 2 == 0
        wave = np.repeat(rng.choice([0, 2], 40), 30)
        side = np.repeat(rng.choice([0, 2], 40), 30)
        if not busy:
            wave = np.where(rng.random(1200) < 0.1, wave, 1)
            side = np.where(np.arange(1200) < 120, side, 1)
        ts.append(d * DAY + np.arange(1200, dtype=np.int64) * 10 * S)
        y.append(wave)
        up.append(np.where(side == 2, 0.8, 0.1))
        down.append(np.where(side == 0, 0.8, 0.1))
    ts, y, up, down = (np.concatenate(a) for a in (ts, y, up, down))
    c = find_clusters(aggregate(ts, up, down, spacing_s=10, scale_s=50, vote_min=0.2), RULE)
    out = shuffled_days_null(ts, y, c, U, spacing_s=10, gap_s=60, permutations=200, seed=0)
    assert out["precision"]["p_value"] < 0.05 < out["hit_rate"]["p_value"]


def test_the_null_uses_another_day_at_the_same_time_of_day():
    # two days: the only other day is fixed, so the null has a single value
    n = 20
    ts = np.concatenate([np.arange(n, dtype=np.int64) * 10 * S + d * DAY for d in (0, 1)])
    y = np.concatenate([np.full(n, 2), np.ones(n, int)])
    _, up, down = votes("U" * n + "." * n)
    c = find_clusters(aggregate(ts, up, down, spacing_s=10, scale_s=50, vote_min=0.2), RULE)

    def null():
        return shuffled_days_null(ts, y, c, U, spacing_s=10, gap_s=60, permutations=20, seed=0)

    out = null()
    assert out["precision"]["observed"] == 1 and out["precision"]["null_mean"] == 0
    assert out["detection"]["observed"] == 1
    y[n + 4] = 2  # the label at the opening's time of day decides, and no other
    assert null()["precision"]["null_mean"] == 1


def test_one_day_has_no_null():
    ts, r, c = clusters("U" * 20)
    assert (
        shuffled_days_null(
            ts, np.ones(20, int), c, U, spacing_s=10, gap_s=60, permutations=9, seed=0
        )
        is None
    )
