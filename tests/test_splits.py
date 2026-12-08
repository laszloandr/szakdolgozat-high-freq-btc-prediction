"""Features and splits config, and the minimal split module (hft.datasets.splits; D4)."""

from datetime import date
from pathlib import Path

import pytest
import yaml

from hft.config import ConfigError, load_config
from hft.datasets.splits import Split, TestSplitError, days, split_of

BASE = {
    "run": {"name": "t", "seed": 0, "data_root": "/tmp/x", "device": "cpu"},
    "features": {
        "book": "bybit-spot-BTCUSDT",
        "start": "2025-05-01",
        "end": "2025-05-14",
        "grid_ms": 200,
        "depth": 10,
        "gap_max_s": 2.0,
        "norm_days": 5,
        "tick": 0.1,
    },
    "splits": {
        "embargo_days": 1,
        "warmup": ["2025-05-01", "2025-05-05"],
        "train": ["2025-05-06", "2025-05-09"],
        "val": ["2025-05-11", "2025-05-11"],
        "test": ["2025-05-13", "2025-05-14"],
    },
}


def load(tmp_path: Path, **changes):
    data = yaml.safe_load(yaml.safe_dump(BASE))
    for path, value in changes.items():
        section, key = path.split("__")
        data[section][key] = value
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump(data))
    return load_config(f)


def test_valid_config(tmp_path):
    cfg = load(tmp_path)
    assert cfg.splits.train == (date(2025, 5, 6), date(2025, 5, 9))


@pytest.mark.parametrize(
    "change",
    [
        {"splits__val": ["2025-05-10", "2025-05-11"]},  # no embargo day after train
        {"splits__test": ["2025-05-11", "2025-05-14"]},  # overlaps val
        {"splits__train": ["2025-05-07", "2025-05-09"]},  # gap after warm-up
        {"splits__warmup": ["2025-05-02", "2025-05-05"]},  # warm-up shorter than norm_days
        {"splits__test": ["2025-05-13", "2025-05-20"]},  # beyond features.end
        {"splits__val": ["2025-05-12", "2025-05-11"]},  # end before start
        {"features__tick": 0.3},  # not 1 / integer
        {"features__gap_max_s": 2.0005},  # not whole milliseconds
    ],
)
def test_invalid_configs_fail_before_any_work(tmp_path, change):
    with pytest.raises(ConfigError):
        load(tmp_path, **change)


def test_days_of_each_split(tmp_path):
    s = load(tmp_path).splits
    assert days(s, Split.TRAIN) == [date(2025, 5, d) for d in range(6, 10)]
    assert days(s, Split.VAL) == [date(2025, 5, 11)]
    assert days(s, Split.WARMUP)[0] == date(2025, 5, 1)


def test_test_split_is_guarded(tmp_path):
    s = load(tmp_path).splits
    with pytest.raises(TestSplitError):
        days(s, Split.TEST)
    assert days(s, Split.TEST, allow_test=True) == [date(2025, 5, 13), date(2025, 5, 14)]


def test_split_of_a_day(tmp_path):
    s = load(tmp_path).splits
    assert split_of(s, date(2025, 5, 7)) is Split.TRAIN
    assert split_of(s, date(2025, 5, 10)) is None  # embargo
    assert split_of(s, date(2025, 5, 14)) is Split.TEST
