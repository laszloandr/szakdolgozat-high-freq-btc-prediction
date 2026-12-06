"""Raw-file deletion is safe: only verified, listed, unchanged files inside the raw directory go."""

from datetime import date

import pytest
from lob_factory import ASKS10, BIDS10, DAY, delta, full_cfg, good_day, snap, write_raw

from hft.data.cleanup import cleanup_all, cleanup_day
from hft.data.ingest import convert_step, verify_step
from hft.data.store import Store


def converted(tmp_path, *, verify=True, messages=None, **overrides):
    cfg = full_cfg(tmp_path, **overrides)
    store = Store(cfg.run.data_root, cfg.ingest)
    raw = write_raw(cfg.ingest.raw_dir, DAY, messages or good_day())
    convert_step(store, DAY, run_id="r1")
    if verify:
        verify_step(store, DAY, run_id="r1")
    return store, raw


def test_verified_day_is_deleted_and_recorded(tmp_path):
    store, raw = converted(tmp_path)
    outcome = cleanup_day(store, DAY, dry_run=False, run_id="r2")
    assert outcome.action == "deleted"
    assert not raw.exists()
    assert store.parquet(DAY).exists()
    record = store.load(DAY)
    assert record["status"]["raw_deleted"] is not None
    assert record["runs"]["raw_deleted"] == "r2"


def test_dry_run_only_reports(tmp_path):
    store, raw = converted(tmp_path)
    before = store.load(DAY)
    outcome = cleanup_day(store, DAY, dry_run=True)
    assert outcome.action == "would_delete"
    assert raw.exists()
    assert store.load(DAY) == before


def test_unverified_day_is_refused(tmp_path):
    store, raw = converted(tmp_path, verify=False)
    outcome = cleanup_day(store, DAY, dry_run=False)
    assert outcome.action == "refused"
    assert "verified" in outcome.reason
    assert raw.exists()


def test_failed_conversion_keeps_the_raw_file(tmp_path):
    bad = [snap(600, 10, BIDS10, ASKS10), delta(800, 11, [("200", "1")])]  # crossed: fail
    store, raw = converted(tmp_path, messages=bad, verify=False)
    assert store.load(DAY)["status"]["failed"]["phase"] == "convert"
    outcome = cleanup_day(store, DAY, dry_run=False)
    assert outcome.action == "refused"
    assert raw.exists()


def test_path_outside_the_raw_directory_is_refused(tmp_path):
    store, raw = converted(tmp_path)
    outside = tmp_path / "elsewhere" / raw.name
    outside.parent.mkdir()
    outside.write_bytes(raw.read_bytes())
    record = store.load(DAY)
    record["raw"]["path"] = str(outside)
    store.save(DAY, record)
    outcome = cleanup_day(store, DAY, dry_run=False)
    assert outcome.action == "refused"
    assert "outside" in outcome.reason
    assert outside.exists() and raw.exists()


def test_symlink_leading_out_of_the_raw_directory_is_refused(tmp_path):
    store, raw = converted(tmp_path)
    target = tmp_path / "precious.data.zip"
    raw.rename(target)
    raw.symlink_to(target)
    outcome = cleanup_day(store, DAY, dry_run=False)
    assert outcome.action == "refused"
    assert target.exists()


def test_changed_raw_file_is_refused(tmp_path):
    store, raw = converted(tmp_path)
    raw.write_bytes(raw.read_bytes() + b"x")
    outcome = cleanup_day(store, DAY, dry_run=False)
    assert outcome.action == "refused"
    assert "checksum" in outcome.reason
    assert raw.exists()


def test_damaged_parquet_is_refused(tmp_path):
    store, raw = converted(tmp_path)
    store.parquet(DAY).write_bytes(b"not parquet")
    outcome = cleanup_day(store, DAY, dry_run=False)
    assert outcome.action == "refused"
    assert raw.exists()


def test_deletion_switched_off_deletes_nothing(tmp_path):
    store, raw = converted(tmp_path, delete_raw=False)
    outcome = cleanup_day(store, DAY, dry_run=False)
    assert outcome.action == "disabled"
    assert raw.exists()


def test_day_without_manifest_is_never_touched(tmp_path):
    cfg = full_cfg(tmp_path)
    store = Store(cfg.run.data_root, cfg.ingest)
    raw = write_raw(cfg.ingest.raw_dir, DAY, good_day())
    assert cleanup_day(store, DAY, dry_run=False).action == "nothing"
    assert raw.exists()


def test_cleanup_all_handles_leftovers_and_reports_unlisted_files(tmp_path):
    store, raw = converted(tmp_path)
    stray = store.cfg.raw_dir / "2025-05-02_BTCUSDT_ob200.data.zip"
    stray.write_bytes(b"left by the browser")
    note = store.cfg.raw_dir / "notes.txt"
    note.write_text("keep me")
    report = cleanup_all(store, dry_run=False)
    assert [o.action for o in report.outcomes] == ["deleted"]
    assert not raw.exists()
    assert stray.exists() and note.exists()
    assert sorted(p.name for p in report.unlisted) == [stray.name, "notes.txt"]


@pytest.mark.parametrize("day", [date(2025, 4, 30)])
def test_day_outside_the_configured_period_is_rejected(tmp_path, day):
    store, _ = converted(tmp_path)
    with pytest.raises(ValueError, match="period"):
        cleanup_day(store, day, dry_run=True)
