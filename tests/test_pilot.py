"""The window pilot end to end on synthetic days, and its configuration (ADR 0006)."""

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml
from book_factory import write_smoke_days
from pydantic import ValidationError

from hft import pipeline
from hft.cli import main
from hft.config import Config, load_config
from hft.datasets.bench import cache_dirs
from hft.datasets.windows import Batch
from hft.eval import pilot_report
from hft.models.baselines import best_cutoffs
from hft.models.deeplob import DeepLOB, DeepLOBForecaster, load_deeplob
from hft.runner import execute
from hft.seed import set_seed
from hft.train import pilot, pilot_worker
from hft.train.loop import train_epoch

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.usefixtures("clean_git")


def smoke(section="pilot", **change) -> dict:
    data = yaml.safe_load((REPO / "configs" / "smoke.yaml").read_text())
    data[section].update(change)
    return data


# --- configuration --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "change", "message"),
    [
        ("pilot", {"history_rows": 79}, "variant C spans 80"),
        ("pilot", {"variants": {"A": {"window": 5, "row_step": 1}}}, "needs the variants"),
        ("pilot", {"val_stride": 12}, "multiple of final_val_stride"),
        ("pilot", {"seeds": [1, 1]}, "distinct"),
        ("pilot", {"history_rows": 86_400 * 5}, "embargo"),
        ("pilot", {"final_val_stride": 10, "val_stride": 10}, None),
        ("evaluation", {"coverage_levels": [0.0]}, "coverage_levels"),
    ],
)
def test_an_invalid_pilot_is_refused_before_any_work(section, change, message):
    if message is None:
        Config.model_validate(smoke(section, **change))
        return
    with pytest.raises(ValidationError, match=message):
        Config.model_validate(smoke(section, **change))


def test_a_cluster_scale_must_fit_the_spacing_of_the_val_points():
    data = smoke(final_val_stride=15, val_stride=15)  # every 3 s; the scales are 2 s and 10 s
    with pytest.raises(ValidationError, match="no multiple of the spacing"):
        Config.model_validate(data)


def test_the_real_config_holds_the_approved_design():
    cfg = load_config(REPO / "configs" / "bybit-spot-btcusdt.yaml")
    p, ev = cfg.pilot, cfg.evaluation
    assert {k: (v.window, v.row_step) for k, v in p.variants.items()} == {
        "A": (100, 1),
        "B": (7, 15),
        "C": (1500, 1),
        "D": (100, 15),
    }
    assert (p.history_rows, p.epochs, p.batch_size, p.seeds) == (1500, 4, 256, (0, 1, 2))
    assert (p.train_stride, p.val_stride, p.final_val_stride) == (300, 300, 50)
    assert (p.learning_rate, p.weight_decay, p.train_chunk_days) == (1e-3, 1e-4, 32)
    u = ev.utility
    assert (u.correct, u.missed, u.false_signal, u.opposite) == (1, -0.1, -1.3, -3.6)
    assert ev.clusters.scales_s == (60, 300, 600, 900)
    assert ev.gate.null_metrics == ("precision", "hit_rate") and ev.comparison.seed_noise


# --- the training loop ----------------------------------------------------------------------------


def toy(n=64, w=8, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    level = rng.normal(0, 0.1, (n, w, 40)).astype(np.float32) + (y[:, None, None] - 1)
    level = level.astype(np.float32)
    zero = np.zeros(n, np.int64)
    return Batch(level, np.empty((n, w, 0), np.float32), y, zero, zero.astype(np.int32))


def test_training_learns_a_separable_toy_and_reports_the_mean_loss():
    set_seed(0)
    net, cpu = DeepLOB(), torch.device("cpu")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    first = train_epoch(net, opt, [toy()], cpu)
    assert first.samples == 64 and first.steps == 1
    assert first.loss == pytest.approx(np.log(3), abs=0.1)  # the scale of the cross-entropy
    for _ in range(40):
        last = train_epoch(net, opt, [toy()], cpu)
    assert last.loss < 0.5 * first.loss
    assert 0 <= last.idle_share < 1


def test_an_empty_epoch_and_a_broken_loss_are_errors():
    net, cpu = DeepLOB(), torch.device("cpu")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="no batch"):
        train_epoch(net, opt, [], cpu)
    bad = toy()
    bad.level[0, 0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        train_epoch(net, opt, [bad], cpu)


# --- the run --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("pilot")
    write_smoke_days(root / "data")
    data = smoke()
    data["run"]["data_root"] = str(root / "data")
    path = root / "pilot.yaml"
    path.write_text(yaml.safe_dump(data))
    cfg = load_config(path)
    assert execute(cfg, pipeline.STAGES).status == "succeeded"
    return cfg, path


@pytest.fixture(scope="module")
def done(built):
    cfg, path = built
    res = pilot.run_pilot(cfg, config_path=path, argv=["hft", "pilot-window"])
    assert res.status == "succeeded", (res.run_dir / "run.log").read_text()[-3000:]
    return cfg, res.run_dir


def frame(run_dir, name, file="predictions.parquet"):
    return pl.read_parquet(run_dir / "settings" / name / file)


def test_every_variant_and_seed_is_scored_on_the_same_points(done):
    _, run_dir = done
    base = pl.read_parquet(run_dir / "baselines" / "baselines.parquet")
    for s in (0, 1):
        for v in "ABCD":
            f = frame(run_dir, f"{s}-{v}")
            for c in ("ts", "y", "change", "block"):
                assert f[c].equals(base[c]), (s, v, c)
            raw = f.select("logit_down", "logit_flat", "logit_up").to_numpy()
            assert raw.dtype == np.float32 and np.isfinite(raw).all()
            p = f.select("p_down", "p_flat", "p_up").to_numpy()
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)
    assert (base["y"] == -1).any()  # points without a label are predicted too (D20)
    assert base.filter(pl.col("y") == -1)["change"].null_count() > 0
    assert set(base["ts"].diff().drop_nulls().unique()) == {5 * 200_000_000}


def test_the_run_record_names_the_partitions_and_never_the_test_split(done):
    _, run_dir = done
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["kind"] == "pilot" and manifest["status"] == "succeeded"
    assert set(manifest["partitions_read"]) == {"train", "warmup", "val", "embargo"}
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["seeds_done"] == [0, 1] and len(metrics["settings"]) == 8
    # the same number of samples for every variant, the first condition of a fair comparison
    assert len({tuple(e["samples"] for e in s["epochs"]) for s in metrics["settings"]}) == 1


def test_a_setting_is_reproducible_on_the_cpu_and_changes_with_the_seed(done, tmp_path):
    cfg, run_dir = done
    dirs = cache_dirs(cfg)
    req = {"feature_dir": dirs["features"], "label_dir": dirs["labels"], "variant": "A", "seed": 0}
    pilot_worker.train(cfg, req, tmp_path)
    again = pl.read_parquet(tmp_path / "predictions.parquet")
    assert again.equals(frame(run_dir, "0-A"))
    assert not again["logit_up"].equals(frame(run_dir, "1-A")["logit_up"])


def request(cfg):
    dirs = cache_dirs(cfg)
    return {"feature_dir": dirs["features"], "label_dir": dirs["labels"]}


def test_a_stored_model_gives_the_stored_predictions(done):
    cfg, run_dir = done
    net, spec, labels = load_deeplob(run_dir / "settings" / "0-D" / "model.pt")
    assert (spec.window_steps, spec.row_step, spec.history_rows) == (6, 15, 80)
    assert labels == cfg.labels
    _, val = pilot_worker._datasets(cfg, request(cfg), "D")
    f = DeepLOBForecaster(net, spec, torch.device("cpu"), batch_size=cfg.pilot.batch_size)
    out = f.predict(val, *val.eval_points(cfg.pilot.final_val_stride))
    stored = frame(run_dir, "0-D").select("logit_down", "logit_flat", "logit_up").to_numpy()
    np.testing.assert_allclose(out.logits, stored, atol=1e-6)


def test_a_seed_gives_every_variant_the_same_weights_and_the_same_batches(built):
    cfg, _ = built

    def start(name, seed):
        seeded = pilot_worker._seeded(cfg, seed)
        ds, _ = pilot_worker._datasets(seeded, request(cfg), name)
        net, optimizer, _ = pilot_worker._network(seeded, ds, seed)
        chunks = [c for e in range(cfg.pilot.epochs) for c in ds.train_chunks(e)]
        points = np.concatenate([np.stack([c.day_idx, c.rows]) for c in chunks], axis=1)
        weights = torch.cat([p.detach().ravel() for p in net.parameters()])
        return weights, points, optimizer.defaults

    weights, points, options = start("A", 0)
    for name in "BCD":
        w, p, o = start(name, 0)
        assert torch.equal(w, weights) and np.array_equal(p, points) and o == options
    w, p, _ = start("A", 1)
    assert not torch.equal(w, weights) and not np.array_equal(p, points)


def test_every_process_ran_the_copy_of_the_code_taken_at_the_start(done):
    _, run_dir = done
    copy = (run_dir / "code" / "hft").resolve()
    for path in [run_dir / "baselines", *(run_dir / "settings").iterdir()]:
        result = json.loads((path / "result.json").read_text())
        assert Path(result["code"]).resolve() == copy
    assert (copy / "eval" / "clusters.py").is_file() and not list(copy.rglob("__pycache__/*.py"))


def test_the_imbalance_cutoffs_come_from_labelled_points_only(done):
    cfg, run_dir = done
    base = pl.read_parquet(run_dir / "baselines" / "baselines.parquet")
    result = json.loads((run_dir / "baselines" / "result.json").read_text())
    known = base.filter(pl.col("y") >= 0)
    down, up = best_cutoffs(known["score_imbalance_l1"].to_numpy(), known["y"].to_numpy())
    assert result["rules"]["imbalance_l1"] == {"down": down, "up": up}


# --- the analysis on planted values ---------------------------------------------------------------


def test_the_pairs_subtract_the_second_variant_from_the_first():
    # planted: A 1, B 10, C 100, D 1000
    value = {"A": 1.0, "B": 10.0, "C": 100.0, "D": 1000.0}
    daily = {v: {0: {7: x}} for v, x in value.items()}
    got = {
        name: pilot_report._combine(daily, a)[0][7] - pilot_report._combine(daily, b)[0][7]
        for name, (a, b, _) in pilot_report.CONTRASTS.items()
    }
    assert got == {
        "D - A": 999,
        "C - A": 99,
        "D - B": 990,
        "B - A": 9,
        "D - C": 900,
        "(C - A) - (D - B)": 99 - 990,
    }


def good(precision=0.7, coverage=0.05, days=40, p=(0.01, 0.01), other=0.3):
    null = {"precision": {"p_value": p[0]}, "hit_rate": {"p_value": p[1]}}
    return {
        "signals": {"precision": precision, "coverage": coverage},
        "days_with_signals": days,
        "precision_at_equal_coverage": {"persistence": other, "imbalance_l1": other},
        "clusters": {"10": {"null": null}},
    }


def gate_of(ev, runs, earned=0.1, baseline=-0.2):
    trade = {s: dict.fromkeys(range(40), earned) for s in runs}
    base = {n: dict.fromkeys(range(40), baseline) for n in pilot_report.BASELINES}
    return pilot_report._gate(runs, trade, base, ev)


def test_a_model_that_meets_every_condition_passes(built):
    g = gate_of(built[0].evaluation, {0: good(), 1: good()})
    assert g["passed"] and all(g["checks"].values())


@pytest.mark.parametrize(
    ("second", "kw", "failed"),
    [
        ({}, {"earned": 0.0}, "signals_earn"),
        ({"coverage": 0.001}, {}, "enough_signals"),
        ({"days": 0}, {}, "enough_signals"),
        ({}, {"baseline": 0.2}, "beats_baselines"),
        ({"other": 0.8}, {}, "beats_baselines"),  # a baseline as sharp at the same coverage
        ({"precision": None}, {}, "beats_baselines"),
        ({"p": (0.2, 0.01)}, {}, "clusters_beat_null"),
        ({"p": (0.01, 0.2)}, {}, "clusters_beat_null"),  # only knows which days are busy
        ({"p": (None, None)}, {}, "clusters_beat_null"),
    ],
)
def test_one_failing_seed_or_condition_fails_the_gate(built, second, kw, failed):
    g = gate_of(built[0].evaluation, {0: good(), 1: good(**second)}, **kw)
    assert not g["passed"] and not g["checks"][failed]
    assert sum(not ok for ok in g["checks"].values()) == 1


def test_clusters_use_the_points_without_a_label(built):
    # D20: dropping the unlabelled points would tear the series apart
    n = 40
    f = pl.DataFrame(
        {
            "ts": np.arange(n, dtype=np.int64) * 1_000_000_000,
            "y": np.where(np.arange(n) % 5 == 4, -1, 2).astype(np.int8),
            "mid2": np.full(n, 100),
            "change": np.zeros(n, np.int64),
            "logit_down": np.full(n, -3, np.float32),
            "logit_flat": np.zeros(n, np.float32),
            "logit_up": np.full(n, 3, np.float32),
        }
    )
    out = pilot_report._clusters(f, built[0].evaluation, 1.0)["10"]
    assert out["clusters"] == 1 and out["duration_s"]["median"] == 30


def test_the_analysis_reports_everything_and_can_be_redone_without_training(done, capsys, tmp_path):
    cfg, run_dir = done
    (first,) = (run_dir / "analysis").iterdir()
    a = json.loads((first / "analysis.json").read_text())
    assert set(a["variants"]) == set("ABCD") and set(a["contrasts"]) == set(pilot_report.DAILY)
    r = a["variants"]["A"]["0"]
    assert len(r["val_log_loss_by_epoch"]) == 2 and len(r["coverage_curve"]) == 2
    assert set(r["clusters"]) == {"2", "10"}
    assert a["truth"]["always_flat"]["trade_utility"] == 0
    assert not any(g["passed"] for g in a["gates"].values())  # two epochs on noise
    text = (first / "report.md").read_text()
    for title in ("Comparison", "Signals", "clusters", "Success gate", "Training"):
        assert title in text
    # another matrix: a second analysis beside the first
    data = yaml.safe_load((run_dir / "config.yaml").read_text())
    data["evaluation"]["utility"]["opposite"] = -5.0
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(data))
    assert main(["pilot-report", run_dir.name, "--config", str(other)]) == 0
    assert "report.md" in capsys.readouterr().out
    assert len(list((run_dir / "analysis").iterdir())) == 2


def test_variants_scored_on_other_points_are_refused(done, tmp_path):
    cfg, run_dir = done
    copy = tmp_path / run_dir.name
    shutil.copytree(run_dir, copy)
    path = copy / "settings" / "0-B" / "predictions.parquet"
    pl.read_parquet(path).slice(1).write_parquet(path)
    with pytest.raises(ValueError, match="same points"):
        pilot_report.analyse(copy, cfg)


def test_a_model_that_only_says_flat_fails_the_gate(done):
    cfg, run_dir = done
    base = pl.read_parquet(run_dir / "baselines" / "baselines.parquet")
    n = len(base)
    flat = base.with_columns(
        pl.Series("logit_down", np.full(n, -5, np.float32)),
        pl.Series("logit_flat", np.full(n, 5, np.float32)),
        pl.Series("logit_up", np.full(n, -5, np.float32)),
    )
    out, daily = pilot_report._network(flat, base, cfg.evaluation, 1.0)
    trade = {0: daily["trade_utility"]}
    gate = pilot_report._gate(
        {0: out}, trade, {k: daily["trade_utility"] for k in pilot_report.BASELINES}, cfg.evaluation
    )
    assert out["signals"]["signals"] == 0 and not gate["passed"]
    assert not any(gate["checks"].values())


def test_a_rehearsal_projects_the_time_and_keeps_nothing(built, capsys):
    cfg, path = built
    assert main(["pilot-window", "--rehearse", "--config", str(path)]) == 0
    run_dir = Path(capsys.readouterr().out.split("(")[1].rstrip(")\n"))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["projected_hours"] > 0 and len(metrics["settings"]) == 4
    assert not list(run_dir.rglob("*.pt")) and not list(run_dir.rglob("*.parquet"))


def test_no_seed_starts_that_would_not_fit(built, monkeypatch):
    cfg, _ = built
    calls = []

    def fake(where, request, module, code):
        calls.append((request["kind"], request.get("seed")))
        now[0] += 1200
        e = {"samples_per_s": 1.0, "idle_share": 0.0, "val_log_loss": 1.0}
        return {"elapsed_s": 1200, "epochs": [e]}, {"footprint_max_bytes": 1, "pressure_max": 1}

    now = [0.0]
    monkeypatch.setattr(pilot, "measure_in_subprocess", fake)
    monkeypatch.setattr(pilot.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(pilot.pilot_report, "analyse", lambda run_dir, cfg: run_dir)
    pilot_cfg = cfg.pilot.model_copy(update={"max_hours": 2.0, "seeds": (0, 1, 2)})
    res = pilot.run_pilot(cfg.model_copy(update={"pilot": pilot_cfg}))
    metrics = json.loads((res.run_dir / "metrics.json").read_text())
    assert metrics["seeds_done"] == [0] and "seed 1" in metrics["stopped_early"]
    assert [c for c in calls if c[1] == 1] == []
