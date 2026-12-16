"""The Bybit module: archive names and addresses, the dated depth, the continuity rules."""

from datetime import date

import pytest
from lob_factory import DAY, full_cfg, ingest_cfg, write_raw
from pydantic import ValidationError

from hft.config import load_config, to_plain
from hft.data import bybit
from hft.data.ingest import DownloadError, download_step
from hft.data.store import Store

SWITCH = date(2025, 8, 21)
DATED = [
    {"start": "2025-05-01", "depth": 500},
    {"start": "2025-08-21", "depth": 200},
]


def dated(tmp_path, **kw):
    values = {"market": "linear", "source_depth": DATED, "end": date(2025, 8, 31)} | kw
    return ingest_cfg(tmp_path, **values)


def test_the_depth_of_a_day_follows_the_dated_list(tmp_path):
    cfg = dated(tmp_path)
    assert cfg.depth_on(date(2025, 5, 1)) == 500
    assert cfg.depth_on(date(2025, 8, 20)) == 500
    assert cfg.depth_on(SWITCH) == 200
    assert cfg.depth_on(date(2025, 8, 31)) == 200


def test_a_single_depth_holds_for_every_day(tmp_path):
    assert ingest_cfg(tmp_path).depth_on(date(2030, 1, 1)) == 200


def test_linear_days_get_their_own_address_file_and_store(tmp_path):
    cfg = full_cfg(
        tmp_path, market="linear", source_depth=DATED, start=date(2025, 8, 20), end=SWITCH
    )
    store = Store(cfg.run.data_root, cfg.ingest)
    urls: list[str] = []

    def fetch(url, timeout):
        urls.append(url)
        raise OSError("offline")

    for day in (date(2025, 8, 20), SWITCH):
        with pytest.raises(DownloadError):
            download_step(store, day, fetch=fetch, sleep=lambda s: None, run_id="r")
    base = "https://example.invalid/orderbook/linear/BTCUSDT"
    assert set(urls) == {
        f"{base}/2025-08-20_BTCUSDT_ob500.data.zip",
        f"{base}/2025-08-21_BTCUSDT_ob200.data.zip",
    }
    assert store.out_dir.name == "bybit-linear-BTCUSDT"
    assert store.raw_paths(SWITCH)[1].name == "2025-08-21_BTCUSDT_ob200.data"


def test_a_raw_file_of_the_other_depth_is_not_taken(tmp_path):
    cfg = full_cfg(tmp_path, market="linear", source_depth=DATED)
    write_raw(cfg.ingest.raw_dir, DAY, [])  # an ob200 file on an ob500 day
    assert Store(cfg.run.data_root, cfg.ingest).find_raw(DAY) is None


@pytest.mark.parametrize(
    ("depths", "message"),
    [
        ([], "empty"),
        ([{"start": "2025-05-02", "depth": 500}], "before"),
        (list(reversed(DATED)), "increasing"),
        ([DATED[0], DATED[0]], "increasing"),
        ([DATED[0], {"start": "2025-08-21", "depth": 5}], "exceed"),
    ],
)
def test_an_inconsistent_depth_list_is_rejected(tmp_path, depths, message):
    with pytest.raises(ValidationError, match=message):
        dated(tmp_path, source_depth=depths)


def test_the_dated_depth_survives_the_stored_config(tmp_path):
    cfg = dated(tmp_path)
    assert type(cfg).model_validate(to_plain(cfg)) == cfg


def test_unknown_market_rejected(tmp_path):
    with pytest.raises(ValidationError, match="market"):
        ingest_cfg(tmp_path, market="inverse")


def test_continuity_rules():
    assert bybit.continues(11, 10)
    assert not bybit.continues(12, 10) and not bybit.continues(10, 10)
    assert bybit.snapshot_kind(7, None) == "opening"
    assert bybit.snapshot_kind(10, 10) == "restatement"
    assert bybit.snapshot_kind(1, 10) == "restart"
    assert bybit.snapshot_kind(1, 1) == "restatement"
    assert bybit.snapshot_kind(500, 10) == "resync"


def test_the_perpetual_config_is_valid_and_consistent():
    from pathlib import Path

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "bybit-perp-btcusdt.yaml")
    i, f, s = cfg.ingest, cfg.features, cfg.splits
    assert (i.source, i.market, i.symbol) == ("bybit", "linear", "BTCUSDT")
    assert f.book == Store(cfg.run.data_root, i).out_dir.name
    assert (f.start, f.end) == (i.start, i.end) == (s.warmup[0], s.test[1])
    assert f.grid_ms == 1000
    assert i.depth_on(date(2025, 8, 20)) == 500 and i.depth_on(SWITCH) == 200
    assert cfg.feature_report.regime_switch is None
    assert cfg.label_evidence.horizons_s == (300, 600)
