"""The horizon pilot: configuration, its report on planted values, and the run on synthetic days."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from book_factory import write_smoke_days
from pydantic import ValidationError

from hft import pipeline
from hft.cli import main
from hft.config import Config, load_config
from hft.datasets.bench import cache_dirs
from hft.datasets.splits import Split
from hft.datasets.windows import WindowDataset
from hft.eval import horizon_report
from hft.features.represent import MODEL_AUX
from hft.models.signals import SINGLE, trailing_means
from hft.runner import execute
from hft.train.horizon_worker import sampled_points
from hft.train.pilot_horizon import horizon_configs
from hft.train.pilot_worker import variant_spec

REPO = Path(__file__).resolve().parents[1]
REAL = REPO / "configs" / "bybit-spot-btcusdt.yaml"
pytestmark = pytest.mark.usefixtures("clean_git")
S = 1_000_000_000
DAY = 86_400 * S


def smoke(**change) -> dict:
    data = yaml.safe_load((REPO / "configs" / "smoke.yaml").read_text())
    data["pilot_horizon"].update(change)
    return data


# --- configuration --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"horizons": [{"horizon_s": 5, "threshold_bps": 0}] * 2}, "distinct"),
        ({"horizons": []}, "not empty"),
        ({"horizons": [{"horizon_s": 0.3, "threshold_bps": 0}]}, "multiple of grid_ms"),
        ({"horizons": [{"horizon_s": 86_390, "threshold_bps": 0}]}, "embargo"),
        ({"logistic_s": [0.2, 5]}, "window"),  # variant A spans 4 s
        ({"flow_s": 0.3}, "multiple of grid_ms"),
        ({"relative": {"history_days": 1, "vote_min": 2, "clip": 1}}, "below vote_min"),
    ],
)
def test_an_invalid_horizon_pilot_is_refused_before_any_work(change, message):
    with pytest.raises(ValidationError, match=message):
        Config.model_validate(smoke(**change))


def test_it_needs_the_window_pilots_training_settings():
    data = smoke()
    del data["pilot"]
    with pytest.raises(ValidationError, match="needs the pilot section"):
        Config.model_validate(data)


def test_the_real_config_holds_the_approved_design():
    ph = load_config(REAL).pilot_horizon
    assert [(h.horizon_s, h.threshold_bps) for h in ph.horizons] == [
        (10, 0.25),
        (30, 0.86),
        (60, 1.35),
        (120, 1.99),
        (300, 3.24),
        (600, 4.74),
    ]
    assert ph.variant == "A" and ph.top_share == 0.01
    assert (ph.relative.history_days, ph.relative.vote_min) == (5, 1)


def test_a_horizon_changes_the_labels_and_nothing_else():
    cfg = load_config(REAL)
    for name, c in horizon_configs(cfg).items():
        assert f"{c.labels.horizon_s:g}s" == name
        assert c.model_copy(update={"labels": cfg.labels}) == cfg


# --- the report on planted values -----------------------------------------------------------------


def planted(strength, seed=0, days=24, n=400):
    """Networks and signals whose scores follow the return with the given strengths."""
    cfg = load_config(REAL)
    rng = np.random.default_rng(seed)
    ts = (np.arange(days)[:, None] * DAY + np.arange(n) * 10 * S).ravel()
    bps = rng.normal(0, 10, len(ts))
    mid2 = np.full(len(ts), 2_000_000)
    change = np.round(bps * mid2 / 1e4).astype(np.int64)
    y = np.where(bps > 4, 2, np.where(bps < -4, 0, 1)).astype(np.int8)

    def lean(k):
        return k * bps / 10 + rng.normal(0, 1, len(ts))

    def frame(x):
        logits = {"logit_down": -x / 2, "logit_flat": np.zeros(len(x)), "logit_up": x / 2}
        return pl.DataFrame(
            {"ts": ts, "day": (ts // DAY).astype(np.int32), "y": y, "mid2": mid2, "change": change}
            | {k: v.astype(np.float32) for k, v in logits.items()}
        )

    signals = frame(lean(strength["logistic"])).with_columns(
        *(pl.Series(f"score_{c}", lean(strength.get(c, 0.0))) for c in SINGLE)
    )
    networks = {s: frame(lean(strength["DeepLOB"])) for s in range(3)}
    return horizon_report.analyse_horizon(cfg, networks, signals, np.array([1, 1, 1]), 10.0)


def test_a_network_better_than_every_signal_is_recognised():
    r = planted({"DeepLOB": 1.0, "logistic": 0.5, "obi_l1": 0.4})
    assert r["beats_every_baseline"]
    auc = {k: v["direction_auc"] for k, v in r["scorers"].items()}
    assert auc["DeepLOB"] > auc["logistic"] > auc["obi_l1"] > 0.6
    assert auc["net_ofi"] == pytest.approx(0.5, abs=0.02)
    assert r["log_loss_against_logistic"]["difference"] < 0
    assert r["log_loss_against_logistic"]["verdict"] == "first better"
    top = r["scorers"]["DeepLOB"]["top"]
    assert top["gross"]["value"] > 10 and 0.005 < top["share"] < 0.02
    assert not r["clears_the_fee"]


def test_one_signal_as_good_as_the_network_is_enough_to_deny_it():
    r = planted({"DeepLOB": 0.6, "logistic": 0.2, "net_ofi_deep": 0.6})
    assert r["against"]["logistic"]["verdict"] == "first better"
    assert r["against"]["net_ofi_deep"]["verdict"] != "first better"
    assert not r["beats_every_baseline"]


def test_the_direction_auc_ignores_a_lean_to_the_days_side():
    day = np.repeat([0, 1], 2000)
    rng = np.random.default_rng(0)
    side = np.where(day == 0, 1.0, -1.0)
    bps = 3 * side + rng.normal(0, 5, 4000)
    score = side + rng.normal(0, 0.1, 4000)  # knows the day, not the point
    a = horizon_report.direction_auc(score, bps, day)
    assert all(abs(x - 0.5) < 0.05 for x in a.values())
    assert horizon_report.metrics.auc(score, bps > 0) > 0.7  # pooled, the lean would count
    assert horizon_report.direction_auc(score, np.zeros(4000), day) == {0: None, 1: None}


def test_points_without_an_outcome_or_a_move_do_not_enter_the_direction_auc():
    bps = np.array([1.0, -1.0, 2.0, -2.0, 0.0, 0.0, np.nan, np.nan])
    score = np.array([4.0, 1.0, 3.0, 2.0, 9.0, -9.0, 9.0, 9.0])
    assert horizon_report.direction_auc(score, bps, np.zeros(8, int)) == {0: 1.0}


def test_the_strongest_points_of_the_report_use_earlier_days_only(monkeypatch):
    r = planted({"DeepLOB": 1.0, "logistic": 0.5}, days=14)
    seen = []
    real = horizon_report.relative.strongest

    def spy(z, ts, history, share):
        seen.append((z, ts, real(z, ts, history, share)))
        return seen[-1][2]

    monkeypatch.setattr(horizon_report.relative, "strongest", spy)
    assert planted({"DeepLOB": 1.0, "logistic": 0.5}, days=14) == r
    assert len(seen) == 8  # three networks and five simple signals
    share = np.mean([top[ts // DAY >= 10].mean() for _, ts, top in seen[:3]])
    assert r["scorers"]["DeepLOB"]["top"]["share"] == pytest.approx(share)
    for z, ts, top in seen:
        day = ts // DAY
        assert top.any() and day[top].min() == 10
        past = np.abs(z[(day >= 8) & (day < 13)])
        np.testing.assert_array_equal(
            top[day == 13], np.abs(z[day == 13]) > np.quantile(past, 0.99)
        )


def test_a_skewed_score_shows_its_side_and_earns_no_drift():
    rng = np.random.default_rng(0)
    n, days = 400, 24
    day = np.repeat(np.arange(days), n)
    ts = day * DAY + np.tile(np.arange(n), days) * 10 * S
    bps = 2 + rng.normal(0, 5, len(ts))  # a rising market
    z = horizon_report.relative.standardise(np.exp(rng.normal(size=len(ts))), ts, 5)
    at = np.flatnonzero(horizon_report.relative.strongest(z, ts, 5, 0.05))
    top = [horizon_report.relative.Events(at, np.sign(z[at]).astype(int))]
    kw = horizon_report._settings(load_config(REAL)) | {"seed_noise": False}
    reach = day >= 10
    got = horizon_report._top(top, bps, day, reach, float(bps[reach].mean()), kw)
    assert got["up_share"] == 1 and got["gross"]["verdict"] == "first better"
    assert abs(got["excess"]["value"]) < 0.6 and got["excess"]["verdict"] == "inconclusive"
    low, high = got["share_by_day"]
    assert low <= got["share"] <= high


@pytest.mark.parametrize(
    ("by_seed", "seeds", "clears"),
    [
        ([25, 26, 27], (22, 30), True),
        ([25, 26, 27], (18, 34), False),
        ([19, 30, 32], (21, 33), False),
    ],
)
def test_clearing_the_fee_takes_every_seed_and_both_intervals(by_seed, seeds, clears):
    p = {"by_seed": by_seed, "interval": (21, 31), "seed_interval": seeds}
    assert horizon_report._above(p, 20) is clears
    assert not horizon_report._above(p | {"interval": (19, 31)}, 20)
    assert not horizon_report._above(p | {"seed_interval": None}, 20)


def test_a_neighbours_yes_is_reported_whatever_the_horizons_own_answer():
    assert horizon_report.neighbour_yes([True, False, True, True, False, False]) == [
        False, True, True, True, True, False,
    ]  # fmt: skip
    assert horizon_report.neighbour_yes([True]) == [False]


def test_a_lone_yes_stands_in_the_report(done):
    _, _, run_dir = done
    (path,) = (run_dir / "analysis").glob("*/analysis.json")
    a = json.loads(path.read_text())
    a["horizons"]["5s"] |= {"beats_every_baseline": True, "neighbour_yes": False}
    a["horizons"]["10s"] |= {"beats_every_baseline": False, "neighbour_yes": True}
    rows = horizon_report.markdown(a).splitlines()
    table = rows[next(i for i, r in enumerate(rows) if "Beats every one" in r) :]
    assert table[2].endswith("| **yes** | no |") and table[3].endswith("| not shown | yes |")


# --- the run --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    root = tmp_path_factory.mktemp("horizon")
    write_smoke_days(root / "data")
    data = smoke()
    data["run"]["data_root"] = str(root / "data")
    path = root / "horizon.yaml"
    path.write_text(yaml.safe_dump(data))
    cfg = load_config(path)
    assert execute(cfg, pipeline.STAGES).status == "succeeded"
    assert main(["pilot-horizon", "--config", str(path)]) == 0
    (run_dir,) = [
        m.parent
        for m in (root / "data" / "runs").glob("*/manifest.json")
        if not m.parent.is_symlink() and json.loads(m.read_text())["kind"] == "pilot-horizon"
    ]
    return cfg, path, run_dir


def test_every_horizon_is_trained_and_scored_on_the_same_points(done):
    cfg, _, run_dir = done
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["status"] == "succeeded" and metrics["seeds_done"] == [0, 1]
    assert [s["name"] for s in metrics["settings"]] == ["5s", "10s"] * 2
    times = []
    for name in ("5s", "10s"):
        base = pl.read_parquet(run_dir / "signals" / name / "signals.parquet")
        net = pl.read_parquet(run_dir / "settings" / f"0-{name}" / "predictions.parquet")
        for c in ("ts", "y", "change", "mid2"):
            assert net[c].equals(base[c])
        assert base.select([f"score_{c}" for c in SINGLE]).null_count().sum_horizontal().item() == 0
        times.append(base)
    assert times[0]["ts"].equals(times[1]["ts"])
    assert not times[0]["change"].equals(times[1]["change"])


def test_the_report_is_written_and_can_be_redone(done, capsys):
    _, path, run_dir = done
    (first,) = (run_dir / "analysis").iterdir()
    text = (first / "report.md").read_text()
    for title in ("The question", "before costs", "Probabilities", "relative scale"):
        assert title in text
    assert main(["pilot-report", run_dir.name, "--config", str(path)]) == 0
    assert str(first) in capsys.readouterr().out
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert set(manifest["partitions_read"]) == {"train", "warmup", "val", "embargo"}
    assert {i["horizon"] for i in manifest["inputs"]} == {"5s", "10s"}


def test_trailing_means_are_those_of_the_windows(done):
    cfg, *_ = done
    dirs = cache_dirs(cfg)
    spec = variant_spec(cfg, "A")
    spec = type(spec).model_validate(spec.model_dump() | {"aux": MODEL_AUX})
    ds = WindowDataset(
        cfg, Split.TRAIN, feature_dir=dirs["features"], label_dir=dirs["labels"], spec=spec
    )
    points = sampled_points(ds, 2)
    union = sorted(p for e in (0, 1) for p in zip(*ds.train_points(e), strict=True))
    assert list(zip(*points, strict=True)) == union  # what the network sees in two epochs
    got = trailing_means(ds, points, [1, 5, 20])
    window = ds.read(*points).aux.astype(np.float64)
    for i, n in enumerate((1, 5, 20)):
        np.testing.assert_allclose(got[:, i], window[:, -n:].mean(axis=1), atol=1e-6)


def test_the_rehearsal_projects_and_keeps_no_model(done, capsys):
    _, path, _ = done
    assert main(["pilot-horizon", "--rehearse", "--config", str(path)]) == 0
    run_dir = Path(capsys.readouterr().out.split("(")[1].rstrip(")\n"))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["projected_hours"] > 0 and len(metrics["signals"]) == 1
    assert not list(run_dir.rglob("*.pt"))
