"""`hft bench-threads`: batch preparation on 1, 2, 4, 8 threads (ADR 0005 A9, decision 32)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from book_factory import write_smoke_days
from pydantic import ValidationError

from hft import pipeline
from hft.cli import main
from hft.config import Config, DatasetConfig, load_config
from hft.datasets.bench import cache_dirs
from hft.datasets.thread_bench import run_thread_bench, setting_order
from hft.datasets.thread_bench_worker import measure
from hft.runner import execute

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.usefixtures("clean_git")
MAX_INPUT = {
    "price": "bps",
    "volume": "log1p",
    "aux": ["mid_return", "obi_l1", "obi_l10", "net_ofi", "absolute_ofi_sum", "net_ofi_deep"],
}


def smoke_data(**bench) -> dict:
    data = yaml.safe_load((REPO / "configs" / "smoke.yaml").read_text())
    data["bench_threads"].update(bench)
    return data


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_smoke_days(tmp_path / ".smoke")
    path = tmp_path / "threads.yaml"
    path.write_text(yaml.safe_dump(smoke_data(repetitions=1)))
    cfg = load_config(path)
    assert execute(cfg, pipeline.STAGES).status == "succeeded"
    return cfg, path


# --- configuration ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"threads": [1, 1]}, "duplicates"),
        ({"threads": [0, 2]}, "positive"),
        ({"threads": []}, "empty"),
        ({"threads": [1, 4], "queue_depth": 4}, "queue_depth"),
        ({"threads": [2, 4], "queue_depth": 8}, "must include 1"),
        ({"chunks": 1}, "greater than or equal to 2"),
        ({"repetitions": 0}, "greater than or equal to 1"),
        ({"inputs": []}, "inputs"),
        ({"split": "val"}, "train"),
    ],
)
def test_invalid_bench_threads_sections_are_refused(change, message):
    with pytest.raises(ValidationError, match=message):
        Config.model_validate(smoke_data(**change))


def test_bench_threads_needs_the_dataset_section():
    data = smoke_data()
    for name in ("dataset", "bench_data", "bench_chunks"):
        data.pop(name)
    with pytest.raises(ValidationError, match="bench_threads needs the dataset section"):
        Config.model_validate(data)


def test_bench_threads_needs_enough_chunks_in_an_epoch():
    # smoke: 4 train days in chunks of at most 2 days, so an epoch has 2 chunks
    with pytest.raises(ValidationError, match="3 chunks"):
        Config.model_validate(smoke_data(chunks=3))


def test_the_settings_rotate_per_repetition_with_the_inline_reference_first():
    assert setting_order((1, 2, 4, 8), inline=True, rep=0) == [0, 1, 2, 4, 8]
    assert setting_order((1, 2, 4, 8), inline=True, rep=1) == [1, 2, 4, 8, 0]
    assert setting_order((1, 2), inline=False, rep=1) == [2, 1]


def test_the_real_config_holds_the_decided_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    b = load_config(REPO / "configs" / "bybit-spot-btcusdt.yaml").bench_threads
    assert b.threads == (1, 2, 4, 8) and b.inline_reference is True
    assert (b.queue_depth, b.chunks, b.repetitions) == (16, 2, 3)
    # the rerun after ADR 0005 A10 at the decided window (decision 20, developer 2026-12-14)
    assert (b.window, b.batch_size) == (1500, 1024)


# --- the worker -------------------------------------------------------------------------------


@pytest.mark.parametrize("aux_input", [False, True])
def test_every_thread_count_reads_the_same_samples_and_values(built, aux_input):
    cfg, _ = built
    dirs = cache_dirs(cfg)
    spec = cfg.dataset.model_dump() | {"window": 20} | (MAX_INPUT if aux_input else {})
    results = {
        t: measure(
            cfg,
            DatasetConfig.model_validate(spec),
            dirs["features"],
            dirs["labels"],
            threads=t,
            rep=0,
            chunks=2,
            batch_size=8,
            queue_depth=4,
            verify=True,
        )
        for t in (0, 1, 2, 4)
    }
    first = results[0]
    for r in results.values():
        assert r["order_sha256"] == first["order_sha256"]
        assert r["data_sha256"] == first["data_sha256"]
        assert r["samples"] == first["samples"] > 0
        assert r["batches"] > 0
        assert r["latency_s"]["p50"] <= r["latency_s"]["p95"] <= r["latency_s"]["p99"]
        assert 0 <= r["starvation"]["share"] <= 1
        assert r["starvation"]["count"] <= r["batches"]
        assert len(r["starvation"]["chunk_switch_wait_s"]) == 2
        assert r["cpu"]["user_s"] > 0 and r["cpu"]["cores_used"] > 0
        assert r["chunks_held_max"] == 1
        assert len(r["per_chunk_load_s"]) == 2
    assert first["threads"] == 0 and first["in_flight_max"] is None
    assert results[4]["in_flight_max"] <= 4


# --- the tracked run --------------------------------------------------------------------------


def test_bench_threads_records_every_setting_and_the_scaling(built):
    cfg, path = built
    res = run_thread_bench(cfg, config_path=path, argv=["hft", "bench-threads"])
    assert res.status == "succeeded"
    manifest = json.loads((res.run_dir / "manifest.json").read_text())
    assert manifest["kind"] == "bench"
    assert set(manifest["partitions_read"]) == {"train", "warmup"}  # data-separation.md
    metrics = json.loads((res.run_dir / "metrics.json").read_text())
    assert metrics["kind"] == "bench_threads" and metrics["data_path_only"] is True
    assert metrics["status"] == "succeeded"
    assert metrics["settings_done"] == metrics["settings_expected"] == 6
    settings = metrics["settings"]
    assert len(settings) == 6  # 1 repetition x 2 inputs x (inline + 2 thread counts)
    assert [s["run_order"] for s in settings] == list(range(1, 7))
    assert len({s["order_sha256"] for s in settings}) == 1
    for s in settings:
        assert s["samples_per_s"] > 0 and s["est_train_epoch_s"] > 0
        assert s["queue_depth"] == 3 and s["window"] == 20 and s["batch_size"] == 8
        assert s["label"] == ("inline" if s["threads"] == 0 else f"{s['threads']} threads")
        one = next(x for x in settings if x["threads"] == 1 and x["input"] == s["input"])
        assert s["speedup_vs_1_thread"] == pytest.approx(s["samples_per_s"] / one["samples_per_s"])
        if s["threads"]:
            assert s["efficiency"] == pytest.approx(s["speedup_vs_1_thread"] / s["threads"])
        else:
            assert s["efficiency"] is None
        where = res.run_dir / "settings" / f"{s['run_order']:03d}"
        assert (where / "monitor.json").is_file() and not (where / "worker.log").exists()
        if sys.platform == "darwin":
            assert s["page_cache"]["resident_after_evict"] == 0.0
            assert s["system"]["pressure_max"] in (1, 2, 4)


def test_cli_runs_bench_threads(built, capsys):
    _, path = built
    assert main(["bench-threads", "--config", str(path)]) == 0
    assert "succeeded" in capsys.readouterr().out


def test_the_thread_worker_does_not_import_torch():
    code = "import sys, hft.datasets.thread_bench_worker; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_a_failed_run_leaves_a_metrics_file_that_says_so(built, monkeypatch):
    from hft.datasets import thread_bench

    cfg, path = built
    real, calls = thread_bench.measure_in_subprocess, []

    def fail_second(*a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("worker died")
        return real(*a, **kw)

    monkeypatch.setattr(thread_bench, "measure_in_subprocess", fail_second)
    res = run_thread_bench(cfg, config_path=path)
    assert res.status == "failed"
    metrics = json.loads((res.run_dir / "metrics.json").read_text())
    assert metrics["status"] == "failed"
    assert metrics["settings_done"] == 1 < metrics["settings_expected"] == 6
