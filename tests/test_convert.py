"""Converting one raw day file into the day's Parquet, and re-verifying the written file."""

import hashlib

import polars as pl
import pyarrow.parquet as pq
from lob_factory import ASKS10, BIDS10, DAY, DAY_MS, delta, good_day, ingest_cfg, snap, write_raw

from hft.data.convert import convert_day
from hft.data.schema import book_schema, level_columns
from hft.data.verify import verify_day


def test_level_columns_have_stable_names_and_order():
    assert level_columns(2) == [
        "bid_0_price",
        "bid_0_size",
        "bid_1_price",
        "bid_1_size",
        "ask_0_price",
        "ask_0_size",
        "ask_1_price",
        "ask_1_size",
    ]
    assert book_schema(10).names[:6] == ["ts", "cts", "u", "seq", "valid", "segment"]
    assert len(book_schema(10).names) == 46


def test_convert_writes_sorted_full_precision_rows(tmp_path):
    cfg = ingest_cfg(tmp_path)
    raw = write_raw(cfg.raw_dir, DAY, good_day(n_deltas=3))
    out = tmp_path / "out" / "2025-05-01.parquet"
    result = convert_day(raw, out, DAY, cfg)
    assert result["passed"], result
    assert result["raw"]["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert result["raw"]["bytes"] == raw.stat().st_size
    df = pl.read_parquet(out)
    assert df.height == result["rows"] == 4
    assert df["ts"].dtype == pl.Datetime("ms", "UTC")
    assert df["ts"].dt.epoch("ms").to_list() == [DAY_MS + t for t in (600, 800, 1000, 1200)]
    assert df["bid_0_size"].to_list() == [1.0, 2.0, 3.0, 4.0]
    assert df["bid_9_price"][0] == 91.5 and df["ask_9_price"][0] == 110.0
    assert df["valid"].all()
    assert df["segment"].dtype == pl.Int32 and df["segment"].to_list() == [0, 0, 0, 0]
    assert verify_day(out, expected_rows=4, levels=10) == []


def test_zip_and_plain_files_give_identical_output(tmp_path):
    cfg = ingest_cfg(tmp_path)
    zipped = write_raw(tmp_path / "a", DAY, good_day(), zipped=True)
    plain = write_raw(tmp_path / "b", DAY, good_day(), zipped=False)
    convert_day(zipped, tmp_path / "z.parquet", DAY, cfg)
    convert_day(plain, tmp_path / "p.parquet", DAY, cfg)
    assert pl.read_parquet(tmp_path / "z.parquet").equals(pl.read_parquet(tmp_path / "p.parquet"))


def test_a_failing_check_writes_no_parquet(tmp_path):
    cfg = ingest_cfg(tmp_path, checks={"crossed_book": "fail"})
    msgs = [snap(600, 10, BIDS10, ASKS10), delta(800, 11, [("200", "1")])]
    raw = write_raw(cfg.raw_dir, DAY, msgs)
    out = tmp_path / "out.parquet"
    result = convert_day(raw, out, DAY, cfg)
    assert not result["passed"]
    assert result["failed_checks"] == ["crossed_book"]
    assert not out.exists()
    assert not list(tmp_path.glob("*.tmp"))
    assert raw.exists()


def test_a_warning_check_still_writes(tmp_path):
    cfg = ingest_cfg(tmp_path, checks={"crossed_book": "warn"})
    msgs = [snap(600, 10, BIDS10, ASKS10), delta(800, 11, [("200", "1")])]
    result = convert_day(write_raw(cfg.raw_dir, DAY, msgs), tmp_path / "o.parquet", DAY, cfg)
    assert result["passed"]
    assert result["warnings"] == ["crossed_book"]


def test_verify_detects_wrong_row_count_schema_and_order(tmp_path):
    cfg = ingest_cfg(tmp_path)
    out = tmp_path / "o.parquet"
    convert_day(write_raw(cfg.raw_dir, DAY, good_day()), out, DAY, cfg)
    assert any("rows" in p for p in verify_day(out, expected_rows=5, levels=10))
    assert any("schema" in p for p in verify_day(out, expected_rows=4, levels=9))

    table = pq.read_table(out)
    reversed_ts = table.take(list(range(table.num_rows - 1, -1, -1)))
    pq.write_table(reversed_ts, tmp_path / "r.parquet")
    assert any("order" in p for p in verify_day(tmp_path / "r.parquet", 4, levels=10))
    assert any("cannot open" in p for p in verify_day(tmp_path / "nope.parquet", 4, levels=10))


def test_raw_zip_with_unexpected_member_is_rejected(tmp_path):
    import zipfile

    cfg = ingest_cfg(tmp_path)
    raw = cfg.raw_dir / "2025-05-01_BTCUSDT_ob200.data.zip"
    raw.parent.mkdir(parents=True)
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("other.data", b"")
    result = convert_day(raw, tmp_path / "o.parquet", DAY, cfg)
    assert not result["passed"]
    assert "member" in result["error"]
