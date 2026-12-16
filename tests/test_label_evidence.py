"""Threshold evidence (hft.labels.evidence), the label config and the label stages (ADR 0003)."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml
from book_factory import write_smoke_days
from test_splits import BASE

from hft.config import ConfigError, LabelsConfig, load_config
from hft.features import report as feature_report
from hft.features.represent import mid_half_ticks
from hft.features.stage import FEATURES, load_day
from hft.labels import report as label_report
from hft.labels.evidence import (
    EDGES_BPS,
    day_evidence,
    histogram_quantile,
    summarise,
)
from hft.labels.forward import NO_LABEL, labels
from hft.labels.stage import LABELS
from hft.runner import execute

REPO = Path(__file__).resolve().parents[1]
M = 2_000_000  # mid2 in half-ticks; 1 bps of it is 200 half-ticks


def ints(*v):
    return np.array(v, np.int64)


def blocks(*v):
    return np.array(v, np.int32)


# --- histogram quantiles (ADR 0003 C6) --------------------------------------------------------


def hist_of(values_bps):
    h, _ = np.histogram(np.clip(values_bps, EDGES_BPS[0], EDGES_BPS[-1]), EDGES_BPS)
    return h


def test_bins_have_about_one_percent_relative_width():
    ratio = EDGES_BPS[1:] / EDGES_BPS[:-1]
    assert np.allclose(ratio, ratio[0]) and 1.0 < ratio[0] <= 1.0101


def test_quantile_from_the_histogram_is_within_the_bin_resolution():
    rng = np.random.default_rng(0)
    x = rng.lognormal(0.0, 1.5, 100_000)
    for q in (0.1, 1 / 3, 0.5, 0.9):
        exact = np.quantile(x, q)
        approx = histogram_quantile(0, hist_of(x), len(x), q)
        assert approx == pytest.approx(exact, rel=0.011)


def test_quantile_is_zero_while_the_exact_zeros_cover_it():
    h = hist_of(np.array([1.0, 2.0]))
    assert histogram_quantile(3, h, 5, 0.6) == 0.0
    assert histogram_quantile(3, h, 5, 0.7) == pytest.approx(1.0, rel=0.011)


def test_quantile_of_nothing_is_none():
    assert histogram_quantile(0, np.zeros(len(EDGES_BPS) - 1, np.int64), 0, 0.5) is None


# --- one day ------------------------------------------------------------------------------------


def test_day_counts_are_exact():
    # h = 1: changes +0, +300, -300, +100 half-ticks over 1, then the day ends
    mid2 = ints(M, M, M + 300, M, M + 100)
    b = blocks(0, 0, 0, 0, 0)
    (h1,) = day_evidence(mid2, b, steps=[1], thresholds_bps=[0.0, 1.0], cost_levels_bps=[1.0])
    assert h1.usable == 5 and h1.valid == 4 and h1.zeros == 1
    # θ = 0: one FLAT (the zero), two UP, one DOWN; θ = 1 bps: +300 is UP, -300·1e4 vs 1·(M+300)
    assert h1.up.tolist() == [2, 1] and h1.down.tolist() == [1, 1]
    assert h1.above.tolist() == [2]  # 300 half-ticks > 1 bps twice; 100 is 0.5 bps
    assert h1.hist.sum() == 3
    assert h1.median_abs_bps == pytest.approx(np.median([0, 1.5, 300 / (M + 300) * 1e4, 0.5]))


def test_day_with_no_valid_horizon():
    (h,) = day_evidence(
        ints(M, M), blocks(0, 0), steps=[5], thresholds_bps=[1.0], cost_levels_bps=[1.0]
    )
    assert h.valid == 0 and h.median_abs_bps is None and h.hist.sum() == 0


def test_class_counts_agree_with_the_label_function():
    rng = np.random.default_rng(3)
    mid2 = M + np.cumsum(rng.integers(-40, 41, 2_000))
    b = np.zeros(2_000, np.int32)
    b[700:760] = -1
    b[760:] = 1
    thresholds = [0.0, 0.25, 1.0]
    (h,) = day_evidence(mid2, b, steps=[50], thresholds_bps=thresholds, cost_levels_bps=[2.0])
    for k, th in enumerate(thresholds):
        y = labels(mid2, b, 50, th)
        assert h.valid == (y != NO_LABEL).sum()
        assert h.down[k] == (y == 0).sum() and h.up[k] == (y == 2).sum()


# --- across days ----------------------------------------------------------------------------------


def test_summary_pools_counts_and_shows_the_daily_spread():
    d1, d2, switch = date(2026, 1, 5), date(2026, 5, 5), date(2026, 3, 19)
    calm = ints(M, M, M, M, M)  # every horizon a zero: all FLAT
    busy = ints(M, M + 400, M, M + 400, M)  # alternating ±2 bps moves
    kw = {"steps": [1], "thresholds_bps": [1.0], "cost_levels_bps": [1.0]}
    per_day = {
        d1: day_evidence(calm, blocks(*[0] * 5), **kw),
        d2: day_evidence(busy, blocks(*[0] * 5), **kw),
    }
    rep = summarise(
        per_day,
        horizons_s=[0.2],
        thresholds_bps=[1.0],
        cost_levels_bps=[1.0],
        switch=switch,
        spread_bps={d1: 0.01, d2: 0.02},
    )
    total = rep["groups"]["all"]["horizons"][0]
    assert total["valid"] == 8 and total["zero_share"] == pytest.approx(0.5)
    cls = total["classes"][0]
    assert cls["flat"] == pytest.approx(0.5) and cls["up"] + cls["down"] == pytest.approx(0.5)
    assert cls["daily"]["flat"]["min"] == pytest.approx(0.0)
    assert cls["daily"]["flat"]["max"] == pytest.approx(1.0)
    assert total["above_cost"][0]["share"] == pytest.approx(0.5)
    assert rep["groups"]["200ms"]["days"] == 1 and rep["groups"]["100ms"]["days"] == 1
    assert rep["by_day"]["2026-01-05"]["0.2"]["valid"] == 4


def test_switch_day_is_in_the_total_only():
    switch = date(2026, 3, 19)
    kw = {"steps": [1], "thresholds_bps": [1.0], "cost_levels_bps": [1.0]}
    per_day = {switch: day_evidence(ints(M, M), blocks(0, 0), **kw)}
    rep = summarise(
        per_day,
        horizons_s=[0.2],
        thresholds_bps=[1.0],
        cost_levels_bps=[1.0],
        switch=switch,
        spread_bps={switch: 0.01},
    )
    assert rep["groups"]["all"]["days"] == 1
    assert rep["groups"]["200ms"]["days"] == 0 and rep["groups"]["100ms"]["days"] == 0


def test_without_a_publication_switch_the_total_is_the_only_group():
    day = date(2026, 3, 19)
    kw = {"steps": [1], "thresholds_bps": [1.0], "cost_levels_bps": [1.0]}
    rep = summarise(
        {day: day_evidence(ints(M, M + 400, M), blocks(0, 0, 0), **kw)},
        horizons_s=[0.2],
        thresholds_bps=[1.0],
        cost_levels_bps=[1.0],
        switch=None,
        spread_bps={day: 0.01},
    )
    assert rep["regime_switch"] is None and list(rep["groups"]) == ["all"]
    text = label_report.markdown(rep | {"days_read": ["2026-03-19"]})
    assert "100 ms" not in text and "200ms" not in text and "switch" not in text
    rows = [x for x in text.splitlines() if x.startswith("| 0.2 | 1 |")]
    head = next(x for x in text.splitlines() if x.startswith("| horizon (s) | θ"))
    assert len(rows) == 1 and rows[0].count("|") == head.count("|")


# --- config (ADR 0003 C5) ------------------------------------------------------------------------

EVIDENCE = {"horizons_s": [5, 10], "thresholds_bps": [0, 0.5], "cost_levels_bps": [2, 5]}


def load(tmp_path, evidence=None, labels_=None):
    data = yaml.safe_load(yaml.safe_dump(BASE))
    data["label_evidence"] = evidence or EVIDENCE
    if labels_ is not None:
        data["labels"] = labels_
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump(data))
    return load_config(f)


def test_valid_label_sections(tmp_path):
    cfg = load(tmp_path, labels_={"horizon_s": 60, "threshold_bps": 1.5})
    assert cfg.label_evidence.horizons_s == (5.0, 10.0)
    assert cfg.labels == LabelsConfig(horizon_s=60, threshold_bps=1.5)


@pytest.mark.parametrize(
    "evidence",
    [
        {**EVIDENCE, "horizons_s": [5, 0.3]},  # not a multiple of the 200 ms grid
        {**EVIDENCE, "horizons_s": [86_400]},  # a whole day
        {**EVIDENCE, "horizons_s": [5, 5]},  # duplicate
        {**EVIDENCE, "horizons_s": []},  # empty
        {**EVIDENCE, "thresholds_bps": [-1]},  # negative
        {**EVIDENCE, "cost_levels_bps": [0]},  # a cost level must be positive
    ],
)
def test_invalid_label_evidence(tmp_path, evidence):
    with pytest.raises(ConfigError):
        load(tmp_path, evidence=evidence)


@pytest.mark.parametrize(
    "labels_",
    [
        {"horizon_s": 0.3, "threshold_bps": 1},
        {"horizon_s": 60, "threshold_bps": -1},
        {"horizon_s": 60},
    ],
)
def test_invalid_labels(tmp_path, labels_):
    with pytest.raises(ConfigError):
        load(tmp_path, labels_=labels_)


# --- stages end to end on synthetic days ----------------------------------------------------

pytestmark = pytest.mark.usefixtures("clean_git")


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_smoke_days(tmp_path / ".smoke")
    return load_config(REPO / "configs" / "smoke.yaml")


def outputs(res):
    m = json.loads((res.run_dir / "manifest.json").read_text())
    return {s["name"]: s for s in m["stages"]}


def test_label_report_reads_train_days_only(cfg):
    res = execute(cfg, [FEATURES, feature_report.FEATURE_REPORT, label_report.LABEL_REPORT])
    assert res.status == "succeeded"
    out = Path(outputs(res)["label_report"]["output"])
    rep = json.loads((out / "report.json").read_text())
    assert rep["days_read"] == [f"2025-05-0{d}" for d in (6, 7, 8, 9)]
    assert [h["horizon_s"] for h in rep["groups"]["all"]["horizons"]] == list(
        cfg.label_evidence.horizons_s
    )
    assert "Label evidence" in (out / "report.md").read_text()


def test_label_report_refuses_to_read_after_train(cfg, monkeypatch):
    real_days = label_report.days

    def leaky(s, split, **kw):
        return real_days(s, split, **kw) + [date(2025, 5, 11)]  # a val day

    monkeypatch.setattr(label_report, "days", leaky)
    res = execute(cfg, [FEATURES, feature_report.FEATURE_REPORT, label_report.LABEL_REPORT])
    stage = outputs(res)["label_report"]
    assert stage["status"] == "failed" and stage["error"]["type"] == "LeakError"


def test_labels_stage_writes_one_label_array_per_day(cfg):
    cfg = cfg.model_copy(update={"labels": LabelsConfig(horizon_s=1.0, threshold_bps=0.5)})
    res = execute(cfg, [FEATURES, LABELS])
    assert res.status == "succeeded"
    st = outputs(res)
    features, out = Path(st["features"]["output"]), Path(st["labels"]["output"])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["encoding"] == {"DOWN": 0, "FLAT": 1, "UP": 2, "none": -1}
    assert meta["steps"] == 5 and meta["threshold_bps"] == 0.5
    day = date(2025, 5, 11)  # a val day: labels exist for every day (ADR 0003 C2)
    y = np.load(out / f"date={day:%Y-%m-%d}" / "y.npy")
    cache = load_day(features, day)
    assert y.dtype == np.int8
    assert np.array_equal(
        y, labels(mid_half_ticks(cache["price"]), np.asarray(cache["block"]), 5, 0.5)
    )
    info = meta["days"][f"{day:%Y-%m-%d}"]
    assert sum(info["counts"].values()) == len(y) == info["points"]
    assert info["first_ts_ns"] == int(cache["ts"][0])  # phase 5 checks the alignment (D14)
    assert len(meta["days"]) == 14
    # no class balance of the test split before `hft eval --final` (D4)
    for d in ("2025-05-13", "2025-05-14"):
        assert "counts" not in meta["days"][d] and meta["days"][d]["points"] > 0
