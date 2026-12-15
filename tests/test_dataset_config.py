"""The `dataset` and `bench_data` sections and their checks across sections (ADR 0005)."""

from pathlib import Path

import pytest
import yaml

from hft.config import ConfigError, load_config
from hft.features.represent import MODEL_AUX

REPO = Path(__file__).resolve().parents[1]
FLOORS = {
    "mid_return": 5.6e-6,
    "obi_l1": 0.250,
    "obi_l10": 0.176,
    "net_ofi": 0.088,
    "absolute_ofi_sum": 0.078,
    "net_ofi_deep": 0.179,
}


def base() -> dict:
    data = yaml.safe_load((REPO / "configs" / "smoke.yaml").read_text())
    data["run"]["data_root"] = "/tmp/x"
    data["dataset"] = {
        "window": 100,
        "train_stride": 5,
        "train_chunk_days": 2,  # four smoke train days -> two chunks (bench_threads reads 2)
        "threads": 2,
        "queue_depth": 3,
        "price": "raw",
        "volume": "raw",
        "aux": [],
        "sigma_floor": dict(FLOORS),
    }
    data["bench_data"] = {
        "split": "train",
        "windows": [20, 100],
        "batch_sizes": [8, 32],
        "orders": ["sequential", "shuffled"],
        "inputs": [
            {"price": "raw", "volume": "raw", "aux": []},
            {"price": "bps", "volume": "log1p", "aux": list(MODEL_AUX)},
        ],
        "batches": 3,
    }
    return data


def load(tmp_path: Path, data: dict):
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump(data))
    return load_config(f)


def test_valid_dataset_and_bench_sections(tmp_path):
    cfg = load(tmp_path, base())
    assert cfg.dataset.window == 100 and cfg.dataset.aux == ()
    assert cfg.bench_data.inputs[1].aux == MODEL_AUX


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("price", "usd", "price"),
        ("volume", "sqrt", "volume"),
        ("window", 0, "window"),
        ("train_stride", 0, "train_stride"),
        ("train_chunk_days", 0, "train_chunk_days"),
        ("threads", -1, "threads"),
        ("queue_depth", 0, "queue_depth"),
        ("queue_depth", 2, "must exceed the thread count"),
        ("aux", ["update_count"], "diagnostic"),
        ("aux", ["book_age_ms"], "diagnostic"),
        ("aux", ["obi_l1", "obi_l1"], "duplicate"),
        ("aux", ["obi_l10", "obi_l1"], "schema order"),
        ("aux", ["spread"], "unknown"),
    ],
)
def test_invalid_dataset_values_fail_before_any_work(tmp_path, key, value, match):
    data = base()
    data["dataset"][key] = value
    with pytest.raises(ConfigError, match=match):
        load(tmp_path, data)


@pytest.mark.parametrize("key", ["train_chunk_days", "threads", "queue_depth"])
def test_the_chunk_size_and_the_batch_preparation_are_required(tmp_path, key):
    # ADR 0005 A8 and A9: the developer's values, never a code default
    data = base()
    data["dataset"].pop(key)
    with pytest.raises(ConfigError, match=key):
        load(tmp_path, data)


def test_inline_preparation_needs_no_queue_above_the_threads(tmp_path):
    # threads = 0 prepares every batch in the calling thread (the producer's inline reference)
    data = base()
    data["dataset"].update(threads=0, queue_depth=1)
    cfg = load(tmp_path, data)
    assert (cfg.dataset.threads, cfg.dataset.queue_depth) == (0, 1)


@pytest.mark.parametrize(
    "floors, match",
    [
        ({k: v for k, v in FLOORS.items() if k != "net_ofi_deep"}, "net_ofi_deep"),
        (dict(FLOORS, update_count=1.0), "update_count"),
        (dict(FLOORS, obi_l1=0.0), "positive"),
    ],
)
def test_a_floor_for_exactly_every_model_aux_column(tmp_path, floors, match):
    # decision: all six floors always, independent of the experiment's aux (ADR 0005 A4)
    data = base()
    data["dataset"]["sigma_floor"] = floors
    with pytest.raises(ConfigError, match=match):
        load(tmp_path, data)


def test_embargo_shorter_than_window_horizon_and_stride_is_rejected(tmp_path):
    data = base()
    data["splits"]["embargo_days"] = 0
    with pytest.raises(ConfigError, match="embargo"):
        load(tmp_path, data)


def test_embargo_check_counts_window_horizon_and_stride(tmp_path):
    # a window of one day minus the horizon and less than one stride still fits one embargo day
    data = base()
    data["labels"]["horizon_s"] = 10
    data["dataset"]["window"] = (86_400 - 10) * 5 - 5
    data.pop("bench_data")
    load(tmp_path, data)
    data["dataset"]["window"] += 1
    with pytest.raises(ConfigError, match="embargo"):
        load(tmp_path, data)


@pytest.mark.parametrize("missing", ["labels", "splits", "features"])
def test_dataset_needs_features_splits_and_labels(tmp_path, missing):
    data = base()
    data.pop(missing)
    data.pop("label_evidence", None)
    data.pop("feature_report", None)
    with pytest.raises(ConfigError, match=missing):
        load(tmp_path, data)


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("split", "test", "split"),
        ("split", "warmup", "split"),
        ("windows", [], "windows"),
        ("windows", [0], "windows"),
        ("batch_sizes", [8, 8], "batch_sizes"),
        ("orders", ["random"], "orders"),
        ("inputs", [], "inputs"),
        ("inputs", [{"price": "raw", "volume": "raw", "aux": ["update_count"]}], "diagnostic"),
        ("batches", 0, "batches"),
    ],
)
def test_invalid_bench_values_fail_before_any_work(tmp_path, key, value, match):
    data = base()
    data["bench_data"][key] = value
    with pytest.raises(ConfigError, match=match):
        load(tmp_path, data)


def test_bench_needs_the_dataset_section(tmp_path):
    data = base()
    data.pop("dataset")
    with pytest.raises(ConfigError, match="dataset"):
        load(tmp_path, data)


def test_real_and_smoke_configs_hold_the_decided_dataset_values(tmp_path, monkeypatch):
    # decision 20 (ADR 0002 A20, 2026-12-14): W = 1500; the rounded floors of ADR 0002 A18/A19
    monkeypatch.chdir(tmp_path)
    for name in ("bybit-spot-btcusdt.yaml", "smoke.yaml"):
        cfg = load_config(REPO / "configs" / name)
        assert cfg.dataset.sigma_floor == FLOORS, name
        assert cfg.dataset.train_stride == 5, name
    real = load_config(REPO / "configs" / "bybit-spot-btcusdt.yaml")
    assert real.dataset.window == 1500
    assert real.bench_threads.window == 1500
    assert real.dataset.train_chunk_days == 64  # ADR 0005 A8
    # decision 32, developer 2026-12-15: phase 6's starting values (run 20261214T232441Z-b26595)
    assert (real.dataset.threads, real.dataset.queue_depth) == (4, 8)
    assert (real.dataset.price, real.dataset.volume, real.dataset.aux) == ("raw", "raw", ())
    assert real.bench_data.windows == (100, 1500)
    assert real.bench_data.batch_sizes == (256, 1024)
    assert real.bench_data.batches == 50
