"""`hft bench-chunks`: chunked shuffle read by memmap, preload or prefetch (ADR 0005 A7)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from book_factory import write_smoke_days
from pydantic import ValidationError

from hft import pipeline
from hft.cli import main
from hft.config import DatasetConfig, load_config
from hft.datasets import probes
from hft.datasets.bench import cache_dirs
from hft.datasets.chunk_bench import held_bytes, rotated, run_chunk_bench
from hft.datasets.chunk_bench_worker import chunk_day_plan, measure
from hft.runner import execute

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.usefixtures("clean_git")
MAX_INPUT = {
    "price": "bps",
    "volume": "log1p",
    "aux": ["mid_return", "obi_l1", "obi_l10", "net_ofi", "absolute_ofi_sum", "net_ofi_deep"],
}
darwin = pytest.mark.skipif(sys.platform != "darwin", reason="macOS probes")


def smoke_data(**bench) -> dict:
    data = yaml.safe_load((REPO / "configs" / "smoke.yaml").read_text())
    data["bench_chunks"].update(bench)
    return data


def write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "chunks.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_smoke_days(tmp_path / ".smoke")
    path = write_config(tmp_path, smoke_data(repetitions=1))
    cfg = load_config(path)
    assert execute(cfg, pipeline.STAGES).status == "succeeded"
    return cfg, path


# --- the plan -------------------------------------------------------------------------------


def test_the_day_plan_draws_disjoint_chunks_from_the_split():
    plan = chunk_day_plan(452, seed=7, rep=0, chunk_days=128, chunks=3)
    assert [len(c) for c in plan] == [128, 128, 128]
    days = np.concatenate(plan)
    assert len(set(days.tolist())) == 384 and days.min() >= 0 and days.max() < 452
    assert all((np.diff(c) > 0).all() for c in plan)  # sorted within a chunk
    again = chunk_day_plan(452, seed=7, rep=0, chunk_days=128, chunks=3)
    assert all((a == b).all() for a, b in zip(plan, again, strict=True))


def test_repetitions_draw_different_days():
    a = chunk_day_plan(452, seed=7, rep=0, chunk_days=8, chunks=3)
    b = chunk_day_plan(452, seed=7, rep=1, chunk_days=8, chunks=3)
    assert set(np.concatenate(a).tolist()) != set(np.concatenate(b).tolist())


def test_a_plan_needs_enough_days():
    with pytest.raises(ValueError, match="more than 4 days"):
        chunk_day_plan(4, seed=0, rep=0, chunk_days=2, chunks=3)


def test_the_memory_budget_counts_one_or_two_chunks():
    sizes = [5, 7, 6]
    assert held_bytes("memmap", sizes) == 0
    assert held_bytes("preload", sizes) == 7
    assert held_bytes("prefetch", sizes) == 13  # the largest two consecutive chunks


def test_the_strategy_order_rotates_per_repetition():
    s = ["memmap", "preload", "prefetch"]
    assert rotated(s, 0) == s
    assert rotated(s, 1) == ["preload", "prefetch", "memmap"]
    assert rotated(s, 3) == s


# --- configuration -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"chunks": 2}, "greater than or equal to 3"),
        ({"chunk_days": [2]}, "distinct train days"),
        ({"chunk_days": [1, 1]}, "duplicates"),
        ({"strategies": ["memmap", "memmap"]}, "duplicates"),
        ({"strategies": ["mmap"]}, "memmap"),
        ({"memory_budget_gb": 0}, "greater than 0"),
        ({"split": "val"}, "train"),
    ],
)
def test_invalid_bench_chunks_sections_are_refused(tmp_path, change, message):
    from hft.config import Config

    with pytest.raises(ValidationError, match=message):
        Config.model_validate(smoke_data(**change))


def test_bench_chunks_needs_the_dataset_section():
    from hft.config import Config

    data = smoke_data()
    data.pop("dataset")
    data.pop("bench_data")
    with pytest.raises(ValidationError, match="bench_chunks needs the dataset section"):
        Config.model_validate(data)


# --- probes -------------------------------------------------------------------------------


def test_read_npy_equals_np_load(tmp_path):
    for a in (
        np.arange(12, dtype=np.float32).reshape(3, 4),
        np.array([-1, 0, 2], np.int8),
        np.arange(5, dtype=np.int64),
        np.empty((0, 4), np.float32),
    ):
        path = tmp_path / "a.npy"
        np.save(path, a)
        out = probes.read_npy(path)
        assert out.dtype == a.dtype and out.shape == a.shape and (out == a).all()


def test_read_npy_refuses_a_truncated_file(tmp_path):
    path = tmp_path / "a.npy"
    np.save(path, np.arange(1000, dtype=np.int64))
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(ValueError, match="ends before"):
        probes.read_npy(path)


@darwin
def test_eviction_empties_the_page_cache_of_a_file(tmp_path):
    path = tmp_path / "big.bin"
    path.write_bytes(np.random.default_rng(0).bytes(4 << 20))
    path.read_bytes()
    assert probes.resident_fraction(path) > 0.9
    probes.evict(path)
    assert probes.resident_fraction(path) == 0.0


@darwin
def test_process_and_system_probes_report_numbers():
    usage = probes.proc_rusage()
    assert 1e6 < usage["phys_footprint"] <= usage["lifetime_max_phys_footprint"]
    assert usage["resident_size"] > 1e6 and usage["diskio_bytesread"] >= 0
    assert probes.pressure_level() in probes.PRESSURE_LEVELS
    assert probes.swap_used() >= 0 and probes.free_bytes() > 0
    assert {"pageins", "swapins", "swapouts"} <= set(probes.vm_counters())
    assert probes.disk_bytes_read() > 0
    assert probes.proc_rusage(2**22 + 12345) is None  # no such process


# --- the worker ---------------------------------------------------------------------------


@pytest.mark.parametrize("aux_input", [False, True])
def test_every_strategy_reads_the_same_samples_and_values(built, aux_input):
    cfg, _ = built
    dirs = cache_dirs(cfg)
    spec = cfg.dataset.model_dump() | {"window": 20}
    if aux_input:
        spec |= MAX_INPUT
    results = {
        s: measure(
            cfg,
            DatasetConfig.model_validate(spec),
            dirs["features"],
            dirs["labels"],
            strategy=s,
            rep=0,
            chunk_days=1,
            chunks=3,
            batch_size=8,
            verify=True,
        )
        for s in ("memmap", "preload", "prefetch")
    }
    m, p, f = results["memmap"], results["preload"], results["prefetch"]
    assert m["order_sha256"] == p["order_sha256"] == f["order_sha256"]
    assert m["data_sha256"] == p["data_sha256"] == f["data_sha256"]
    assert m["samples"] == p["samples"] == f["samples"] > 0
    assert [c["days"] for c in m["per_chunk"]] == [c["days"] for c in f["per_chunk"]]
    assert m["chunks_held_max"] == 0 and p["chunks_held_max"] == 1
    assert f["chunks_held_max"] <= 2
    assert m["held_bytes_max"] == 0
    assert p["held_bytes_max"] == max(c["bytes"] for c in p["per_chunk"])
    sizes = [c["bytes"] for c in f["per_chunk"]]
    assert f["held_bytes_max"] == max(a + b for a, b in zip(sizes, sizes[1:], strict=False))
    assert f["hide_loads_with_model_s_per_batch"] >= 0
    assert m["hide_loads_with_model_s_per_batch"] is None


def test_the_samples_are_the_epoch_0_training_points_of_the_chunk_days(built):
    from hft.datasets.chunk_bench_worker import ChunkedDataset, chunk_samples
    from hft.datasets.splits import Split

    cfg, _ = built
    dirs = cache_dirs(cfg)
    spec = DatasetConfig.model_validate(cfg.dataset.model_dump() | {"window": 20})
    ds = ChunkedDataset(
        cfg, Split.TRAIN, feature_dir=dirs["features"], label_dir=dirs["labels"], spec=spec
    )
    plan = chunk_day_plan(len(ds.days), cfg.run.seed, 0, 1, 3)
    chunks = chunk_samples(ds, plan, cfg.run.seed, 0)
    d, r = ds.train_points(epoch=0, shuffle=False)
    for c, days in zip(chunks, plan, strict=True):
        assert set(np.unique(c.day_idx).tolist()) <= set(days.tolist())
        keep = np.isin(d, days)
        expected = sorted(zip(d[keep].tolist(), r[keep].tolist(), strict=True))
        assert sorted(zip(c.day_idx.tolist(), c.rows.tolist(), strict=True)) == expected
    assert any((np.diff(c.rows) < 0).any() for c in chunks)  # shuffled, not in time order


def test_an_unknown_strategy_is_refused(built):
    cfg, _ = built
    dirs = cache_dirs(cfg)
    with pytest.raises(ValueError, match="unknown strategy"):
        measure(
            cfg,
            cfg.dataset,
            dirs["features"],
            dirs["labels"],
            strategy="mmap",
            rep=0,
            chunk_days=1,
            chunks=3,
            batch_size=8,
        )


# --- the tracked run ---------------------------------------------------------------------


def test_bench_chunks_records_every_setting(built):
    cfg, path = built
    res = run_chunk_bench(cfg, config_path=path, argv=["hft", "bench-chunks"])
    assert res.status == "succeeded"
    manifest = json.loads((res.run_dir / "manifest.json").read_text())
    assert manifest["kind"] == "bench"
    assert set(manifest["partitions_read"]) == {"train", "warmup"}  # data-separation.md
    metrics = json.loads((res.run_dir / "metrics.json").read_text())
    assert metrics["kind"] == "bench_chunks" and metrics["data_path_only"] is True
    settings = metrics["settings"]
    assert len(settings) == 6  # 1 repetition x 1 chunk size x 2 inputs x 3 strategies
    assert [s["run_order"] for s in settings] == list(range(1, 7))
    for s in settings:
        assert "skipped" not in s
        assert s["samples_per_s"] > 0 and s["est_train_epoch_s"] > 0
        assert s["latency_s"]["p50"] <= s["latency_s"]["p99"] <= s["latency_s"]["max"]
        assert s["stride"] == 5 and s["window"] == 20 and s["batch_size"] == 8
        assert sum(s["chunk_bytes"]) > 0
        assert s["system"]["footprint_max_bytes"] is None or s["system"]["footprint_max_bytes"] > 0
        assert (res.run_dir / "settings" / f"{s['run_order']:03d}" / "monitor.json").is_file()
        assert not (res.run_dir / "settings" / f"{s['run_order']:03d}" / "worker.log").exists()
        if sys.platform == "darwin":
            assert s["page_cache"]["resident_after_evict"] == 0.0
            assert s["rusage"]["lifetime_max_phys_footprint_bytes"] > 0
            assert s["system"]["pressure_max"] in (1, 2, 4)
    # every strategy and input of a repetition and chunk size reads the same samples
    assert len({s["order_sha256"] for s in settings}) == 1
    for s in settings:
        if s["strategy"] != "memmap":
            # the parent budgets file sizes: the loaded arrays plus one .npy header per file
            files = 5 + sum(c in ("net_ofi", "absolute_ofi_sum", "net_ofi_deep") for c in s["aux"])
            for c, budgeted in zip(s["per_chunk"], s["chunk_bytes"], strict=True):
                assert 0 < budgeted - c["bytes"] <= 128 * files * len(c["days"])


def test_settings_over_the_memory_budget_are_skipped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_smoke_days(tmp_path / ".smoke")
    path = write_config(
        tmp_path,
        smoke_data(
            repetitions=1,
            memory_budget_gb=1e-9,
            inputs=[{"price": "raw", "volume": "raw", "aux": []}],
        ),
    )
    cfg = load_config(path)
    assert execute(cfg, pipeline.STAGES).status == "succeeded"
    res = run_chunk_bench(cfg)
    assert res.status == "succeeded"
    settings = json.loads((res.run_dir / "metrics.json").read_text())["settings"]
    skipped = {s["strategy"]: s for s in settings if s.get("skipped")}
    assert set(skipped) == {"preload", "prefetch"}
    assert all(s["needs_bytes"] > 1 for s in skipped.values())
    assert [s["strategy"] for s in settings if not s.get("skipped")] == ["memmap"]


def test_cli_runs_bench_chunks(built, capsys):
    _, path = built
    assert main(["bench-chunks", "--config", str(path)]) == 0
    assert "succeeded" in capsys.readouterr().out


def test_the_chunk_worker_does_not_import_torch():
    code = "import sys, hft.datasets.chunk_bench_worker; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
