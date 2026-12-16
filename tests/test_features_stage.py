"""The `features` and `feature_report` stages end to end on synthetic days."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from book_factory import store_dir, write_smoke_days

from hft.config import load_config
from hft.features import report
from hft.features.stage import CACHE_COLUMNS, FEATURES, load_day
from hft.runner import RunnerError, execute

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.usefixtures("clean_git")


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_smoke_days(tmp_path / ".smoke")
    return load_config(REPO / "configs" / "smoke.yaml")


def run(cfg, stages=None):
    return execute(cfg, stages or [FEATURES, report.FEATURE_REPORT])


def manifest(res):
    return json.loads((res.run_dir / "manifest.json").read_text())


def output(res, name):
    return Path(next(s["output"] for s in manifest(res)["stages"] if s["name"] == name))


def test_pipeline_writes_cache_stats_and_report(cfg):
    res = run(cfg)
    assert res.status == "succeeded"
    cache = output(res, "features")
    meta = json.loads((cache / "meta.json").read_text())
    assert meta["columns"] == list(CACHE_COLUMNS)
    assert meta["price_columns"][:2] == ["ask_0_price", "bid_0_price"]
    assert meta["ticks_per_unit"] == 10
    day = load_day(cache, date(2025, 5, 6))
    assert isinstance(day["price"], np.memmap)
    assert day["price"].dtype == np.int32 and day["size"].dtype == np.float32
    assert day["ts"].dtype == np.int64 and day["block"].dtype == np.int32
    assert day["net_ofi_deep"].dtype == np.float32  # decision 26
    assert (np.diff(day["ts"]) == 200_000_000).all()
    assert len(list((cache / "stats").glob("*.json"))) == 14

    rep = json.loads((output(res, "feature_report") / "report.json").read_text())
    assert max(rep["modelling"]["days_read"]) == "2025-05-09"  # train ends 2025-05-09
    assert min(rep["modelling"]["days_read"]) == "2025-05-01"  # warm-up feeds the rolling σ
    parts = {(r["partition"], r["regime"]): r["days"] for r in rep["descriptive"]}
    assert parts[("train", "200ms")] == 2 and parts[("train", "switch")] == 1
    assert parts[("test", "100ms")] == 2 and parts[("embargo", "100ms")] == 2
    assert rep["modelling"]["200ms"]["days"] == 2 and rep["modelling"]["all"]["days"] == 4
    deep = rep["modelling"]["all"]["net_ofi_deep"]  # ADR 0002 C3
    assert -1.0 <= deep["corr_with_net_ofi"] <= 1.0
    assert 0.0 <= deep["abs_share_in_top_move_intervals"] <= 1.0
    assert 0.0 < deep["top_move_interval_share"] < 1.0
    assert 0.0 <= deep["msg_abs_share_on_top_moves"] <= 1.0
    assert "net_ofi_deep" in (output(res, "feature_report") / "report.md").read_text()
    assert set(rep["modelling"]["book_age_ms_median_by_day"]) == {
        f"2025-05-0{d}" for d in (6, 7, 8, 9)
    }


def test_without_a_publication_switch_there_is_one_group(cfg):
    r = cfg.feature_report.model_copy(update={"regime_switch": None})
    res = run(cfg.model_copy(update={"feature_report": r}))
    assert res.status == "succeeded"
    rep = json.loads((output(res, "feature_report") / "report.json").read_text())
    assert rep["regime_switch"] is None
    parts = {(r["partition"], r["regime"]): r["days"] for r in rep["descriptive"]}
    assert parts[("train", "all")] == 4 and {reg for _, reg in parts} == {"all"}
    assert rep["modelling"]["all"]["days"] == 4
    assert "200ms" not in rep["modelling"] and "100ms" not in rep["modelling"]
    text = (output(res, "feature_report") / "report.md").read_text()
    assert "switch" not in text and "200ms" not in text


def test_second_run_reuses_both_stages(cfg):
    run(cfg)
    res = run(cfg)
    assert [s["status"] for s in manifest(res)["stages"]] == ["reused", "reused"]


def test_changed_input_day_invalidates_the_cache(cfg, tmp_path):
    first = run(cfg)
    m = store_dir(tmp_path / ".smoke") / "_manifest" / "2025-05-03.json"
    data = json.loads(m.read_text())
    data["raw"]["sha256"] = "0" * 64
    m.write_text(json.dumps(data))
    second = run(cfg)
    keys = [manifest(r)["stages"][0]["key"] for r in (first, second)]
    assert keys[0] != keys[1]


def test_missing_day_is_rejected_before_any_work(cfg, tmp_path):
    (store_dir(tmp_path / ".smoke") / "_manifest" / "2025-05-10.json").unlink()
    with pytest.raises(RunnerError, match="2025-05-10"):
        run(cfg)
    assert not (tmp_path / ".smoke" / "runs").exists()


def test_report_refuses_to_read_after_train(cfg, monkeypatch):
    real_days = report.days

    def leaky(s, split, **kw):
        return real_days(s, split, **kw) + [date(2025, 5, 11)]  # a val day

    monkeypatch.setattr(report, "days", leaky)
    res = run(cfg)
    stages = manifest(res)["stages"]
    assert stages[1]["status"] == "failed" and stages[1]["error"]["type"] == "LeakError"


def test_re_converted_day_invalidates_the_cache(cfg, tmp_path):
    first = run(cfg)
    m = store_dir(tmp_path / ".smoke") / "_manifest" / "2025-05-03.json"
    data = json.loads(m.read_text())
    data["runs"]["converted"] = "20270101T000000Z-111111"
    m.write_text(json.dumps(data))
    second = run(cfg)
    keys = [manifest(r)["stages"][0]["key"] for r in (first, second)]
    assert keys[0] != keys[1]
