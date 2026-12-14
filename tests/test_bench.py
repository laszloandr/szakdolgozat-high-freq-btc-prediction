"""`hft bench-data`: the data-path measurement as a tracked run (ADR 0005 A6)."""

import json
from pathlib import Path

import pytest
import yaml
from book_factory import write_smoke_days

from hft import pipeline
from hft.cli import main
from hft.config import load_config
from hft.datasets.bench import run_bench
from hft.datasets.bench_worker import rss_to_bytes
from hft.runner import RunnerError, execute

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.usefixtures("clean_git")


def test_ru_maxrss_is_normalised_to_bytes():
    assert rss_to_bytes(1000, "darwin") == 1000  # macOS reports bytes
    assert rss_to_bytes(1000, "linux") == 1_024_000  # Linux reports kilobytes
    assert rss_to_bytes(1000, "freebsd14") == 1_024_000


def small_config(tmp_path: Path) -> Path:
    data = yaml.safe_load((REPO / "configs" / "smoke.yaml").read_text())
    data["bench_data"].update(windows=[20], batch_sizes=[8], batches=2)
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_smoke_days(tmp_path / ".smoke")
    path = small_config(tmp_path)
    cfg = load_config(path)
    assert execute(cfg, pipeline.STAGES).status == "succeeded"
    return cfg, path


def test_bench_records_every_setting_as_a_tracked_run(built):
    cfg, path = built
    res = run_bench(cfg, config_path=path, argv=["hft", "bench-data"])
    assert res.status == "succeeded"
    manifest = json.loads((res.run_dir / "manifest.json").read_text())
    assert manifest["kind"] == "bench"
    assert set(manifest["partitions_read"]) == {"train", "warmup", "val"}  # data-separation.md
    assert {i["stage"] for i in manifest["inputs"]} == {"features", "labels"}
    assert set(manifest["floor_bound"]) == {
        "raw/raw/none",
        "bps/log1p/mid_return+obi_l1+obi_l10+net_ofi+absolute_ofi_sum+net_ofi_deep",
    }
    metrics = json.loads((res.run_dir / "metrics.json").read_text())
    assert metrics["data_path_only"] is True and metrics["rss_unit"] == "bytes"
    assert {"cpu", "cores_logical", "memory_bytes", "os"} <= set(metrics["hardware"])
    settings = metrics["settings"]
    assert len(settings) == 4  # 2 inputs x 1 window x 1 batch size x 2 orders
    for s in settings:
        lat = s["latency_s"]
        assert s["batches"] == 2 and s["samples"] == 16 and s["samples_per_s"] > 0
        assert lat["p50"] <= lat["p95"] <= lat["p99"] <= lat["max"]
        assert 1e6 < s["rss_bytes"]["baseline"] <= s["rss_bytes"]["peak"] < 1e11
        assert s["est_train_epoch_s"] > 0 and s["est_val_pass_s"] > 0
        assert s["stride"] == 5
    by_order = {(s["input"], s["order"]): s for s in settings}
    for name in {s["input"] for s in settings}:
        # same stride and the same decision points in both orders: only the order differs
        seq, shuf = by_order[(name, "sequential")], by_order[(name, "shuffled")]
        assert seq["epoch_points"] == shuf["epoch_points"]
    # settings of one order read disjoint slices, in the recorded run order
    assert [s["run_order"] for s in settings] == [1, 2, 3, 4]
    for order in ("sequential", "shuffled"):
        starts = [s["start"] for s in settings if s["order"] == order]
        assert starts == [0, 16]
    assert "not purged" in metrics["page_cache"]


def test_bench_needs_the_caches_and_creates_no_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_smoke_days(tmp_path / ".smoke")  # the store exists; the caches do not
    cfg = load_config(small_config(tmp_path))
    with pytest.raises(RunnerError, match="hft run"):
        run_bench(cfg)
    assert not (tmp_path / ".smoke" / "runs").exists()


def test_cli_runs_the_bench(built, capsys):
    _, path = built
    assert main(["bench-data", "--config", str(path)]) == 0
    assert "succeeded" in capsys.readouterr().out


def test_the_worker_does_not_import_torch():
    # the measured peak memory must be the dataset's, not torch's (about 250 MB)
    import subprocess
    import sys

    code = "import sys, hft.datasets.bench_worker; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_a_missing_upstream_section_gives_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = yaml.safe_load(small_config(tmp_path).read_text())
    data.pop("label_evidence")
    path = tmp_path / "no_evidence.yaml"
    path.write_text(yaml.safe_dump(data))
    from hft.datasets.bench import cache_dirs

    write_smoke_days(tmp_path / ".smoke")
    with pytest.raises(RunnerError, match="label_evidence"):
        cache_dirs(load_config(path))
