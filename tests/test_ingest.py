"""Download and the per-day loop, with a fake HTTP client: no network."""

import hashlib
import io
import json
import urllib.error
from datetime import date, timedelta

import pytest
from lob_factory import DAY, DAY_MS, full_cfg, good_day, raw_name, write_raw, zip_bytes

from hft.data.ingest import DownloadError, download_step, run_ingest
from hft.data.store import Store

pytestmark = pytest.mark.usefixtures("clean_git")


def day_bytes(day: date) -> bytes:
    offset = (day - DAY).days * 86_400_000
    return zip_bytes(day, good_day(day_ms=DAY_MS + offset))


class Response(io.BytesIO):
    def __init__(self, body: bytes, etag: str | None = None):
        super().__init__(body)
        self.headers = {"etag": f'"{etag or hashlib.md5(body).hexdigest()}"'}


class FakeHttp:
    """Serves day zips by URL; `failures` lists exceptions to raise before succeeding."""

    def __init__(self, days, failures=(), watch=None, etag=None):
        self.bodies = {raw_name(d): day_bytes(d) for d in days}
        self.failures = list(failures)
        self.calls: list[str] = []
        self.watch = watch
        self.etag = etag
        self.max_raw_seen = 0

    def __call__(self, url, timeout):
        self.calls.append(url)
        if self.watch is not None:
            present = [p for p in self.watch.iterdir() if p.name.endswith((".zip", ".data"))]
            self.max_raw_seen = max(self.max_raw_seen, len(present) + 1)
        if self.failures:
            raise self.failures.pop(0)
        name = url.rsplit("/", 1)[1]
        if name not in self.bodies:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return Response(self.bodies[name], self.etag)


def days(n: int) -> list[date]:
    return [DAY + timedelta(days=i) for i in range(n)]


def run(tmp_path, http, *, n_days=1, free=10**15, **kw):
    overrides = {"end": DAY + timedelta(days=n_days - 1)} | kw.pop("cfg", {})
    cfg = full_cfg(tmp_path, **overrides)
    sleeps: list[float] = []
    result = run_ingest(
        cfg, fetch=http, sleep=sleeps.append, disk_free=lambda path: free, argv=["test"], **kw
    )
    return cfg, result, sleeps


def test_download_is_atomic_and_checks_the_etag(tmp_path):
    cfg = full_cfg(tmp_path)
    store = Store(cfg.run.data_root, cfg.ingest)
    http = FakeHttp([DAY])
    rec = download_step(store, DAY, fetch=http, sleep=lambda s: None, run_id="r")
    path = cfg.ingest.raw_dir / raw_name(DAY)
    assert rec["source"]["kind"] == "download"
    assert rec["source"]["url"] == f"https://example.invalid/orderbook/spot/BTCUSDT/{raw_name(DAY)}"
    assert path.read_bytes() == day_bytes(DAY)
    assert not list(cfg.ingest.raw_dir.glob("*.part"))
    assert store.load(DAY)["status"]["downloaded"] is not None


def test_retries_with_backoff_then_succeeds(tmp_path):
    cfg = full_cfg(tmp_path)
    store = Store(cfg.run.data_root, cfg.ingest)
    http = FakeHttp([DAY], failures=[urllib.error.URLError("down"), TimeoutError()])
    sleeps: list[float] = []
    rec = download_step(store, DAY, fetch=http, sleep=sleeps.append, run_id="r")
    assert rec["source"]["attempts"] == 3
    assert sleeps == [0.01, 0.02]


def test_etag_mismatch_is_retried_and_finally_fails_without_leaving_a_file(tmp_path):
    cfg = full_cfg(tmp_path)
    store = Store(cfg.run.data_root, cfg.ingest)
    http = FakeHttp([DAY], etag="0" * 32)
    with pytest.raises(DownloadError, match="MD5"):
        download_step(store, DAY, fetch=http, sleep=lambda s: None, run_id="r")
    assert len(http.calls) == 3
    assert not any(cfg.ingest.raw_dir.iterdir())


def test_missing_day_is_not_retried(tmp_path):
    cfg = full_cfg(tmp_path)
    store = Store(cfg.run.data_root, cfg.ingest)
    http = FakeHttp([])
    with pytest.raises(DownloadError, match="404"):
        download_step(store, DAY, fetch=http, sleep=lambda s: None, run_id="r")
    assert len(http.calls) == 1


def test_day_already_present_locally_is_not_downloaded(tmp_path):
    http = FakeHttp(days(1))
    cfg = full_cfg(tmp_path)
    write_raw(cfg.ingest.raw_dir, DAY, good_day(), zipped=False)  # as saved by the browser
    _, result, _ = run(tmp_path, http)
    assert http.calls == []
    assert result.status == "succeeded"
    store = Store(cfg.run.data_root, cfg.ingest)
    assert store.load(DAY)["source"]["kind"] == "local"
    assert store.parquet(DAY).exists()


def test_leftover_part_file_is_not_taken_as_present(tmp_path):
    cfg = full_cfg(tmp_path)
    cfg.ingest.raw_dir.mkdir(parents=True)
    (cfg.ingest.raw_dir / (raw_name(DAY) + ".part")).write_bytes(b"half")
    http = FakeHttp(days(1))
    _, result, _ = run(tmp_path, http)
    assert len(http.calls) == 1
    assert result.status == "succeeded"
    assert not list(cfg.ingest.raw_dir.glob("*.part"))


def test_loop_converts_verifies_and_deletes_each_day(tmp_path):
    http = FakeHttp(days(3))
    cfg, result, _ = run(tmp_path, http, n_days=3)
    store = Store(cfg.run.data_root, cfg.ingest)
    assert result.status == "succeeded"
    for d in days(3):
        status = store.load(d)["status"]
        assert all(status[k] for k in ("downloaded", "converted", "verified", "raw_deleted"))
        assert store.parquet(d).exists()
    assert not any(cfg.ingest.raw_dir.iterdir())
    record = json.loads((result.run_dir / "manifest.json").read_text())
    assert record["kind"] == "ingest"
    assert record["status"] == "succeeded"
    assert [d["status"] for d in record["days"]] == ["done"] * 3
    assert len(record["inputs"]) == 3
    assert all(i["sha256"] for i in record["inputs"])
    assert record["peak_rss_mb"] > 0


def test_raw_files_on_disk_stay_within_the_configured_bound(tmp_path):
    cfg = full_cfg(tmp_path)
    cfg.ingest.raw_dir.mkdir(parents=True)
    http = FakeHttp(days(5), watch=cfg.ingest.raw_dir)
    _, result, _ = run(
        tmp_path, http, n_days=5, cfg={"download": {"workers": 2, "max_raw_days": 2}}
    )
    assert result.status == "succeeded"
    assert http.max_raw_seen <= 2


def test_rerun_repeats_nothing_already_verified(tmp_path):
    http = FakeHttp(days(2))
    cfg, first, _ = run(tmp_path, http, n_days=2)
    store = Store(cfg.run.data_root, cfg.ingest)
    before = {d: store.load(d) for d in days(2)}
    http.calls.clear()
    _, second, _ = run(tmp_path, http, n_days=2)
    assert http.calls == []
    assert {d: store.load(d) for d in days(2)} == before
    record = json.loads((second.run_dir / "manifest.json").read_text())
    assert [d["status"] for d in record["days"]] == ["already_done"] * 2


def test_cleanup_dry_run_keeps_raw_files_and_reports_them(tmp_path):
    http = FakeHttp(days(2))
    cfg, result, _ = run(tmp_path, http, n_days=2, cleanup_dry_run=True)
    store = Store(cfg.run.data_root, cfg.ingest)
    assert result.status == "succeeded"
    assert len(list(cfg.ingest.raw_dir.iterdir())) == 2
    assert all(store.load(d)["status"]["raw_deleted"] is None for d in days(2))
    record = json.loads((result.run_dir / "manifest.json").read_text())
    assert [d["cleanup"] for d in record["days"]] == ["would_delete"] * 2


def test_unavailable_day_is_reported_and_the_rest_continue(tmp_path):
    http = FakeHttp([days(3)[0], days(3)[2]])
    cfg, result, _ = run(tmp_path, http, n_days=3)
    assert result.status == "failed"
    record = json.loads((result.run_dir / "manifest.json").read_text())
    assert [d["status"] for d in record["days"]] == ["done", "failed", "done"]
    assert "404" in record["days"][1]["error"]


def test_low_disk_space_stops_cleanly_before_any_work(tmp_path):
    http = FakeHttp(days(2))
    cfg, result, _ = run(tmp_path, http, n_days=2, free=1, cfg={"min_free_disk_gb": 100})
    assert result.status == "stopped"
    assert http.calls == []
    record = json.loads((result.run_dir / "manifest.json").read_text())
    assert "disk" in record["stop_reason"]
    assert not Store(cfg.run.data_root, cfg.ingest).out_dir.exists() or not list(
        Store(cfg.run.data_root, cfg.ingest).out_dir.glob("*.parquet")
    )


def test_a_failed_conversion_keeps_raw_and_fails_the_run(tmp_path):
    from lob_factory import ASKS10, BIDS10, delta, snap

    cfg = full_cfg(tmp_path)
    bad = [snap(600, 10, BIDS10, ASKS10), delta(800, 11, [("200", "1")])]
    raw = write_raw(cfg.ingest.raw_dir, DAY, bad)
    _, result, _ = run(tmp_path, FakeHttp([]))
    assert result.status == "failed"
    assert raw.exists()
    record = json.loads((result.run_dir / "manifest.json").read_text())
    assert record["days"][0]["status"] == "failed"
    assert "crossed_book" in record["days"][0]["error"]


# --- command line ---------------------------------------------------------------------------


def write_config(tmp_path, *, with_ingest=True):
    import yaml

    from hft.config import to_plain

    cfg = full_cfg(tmp_path)
    data = to_plain(cfg)
    if not with_ingest:
        data.pop("ingest")
    path = tmp_path / "ingest.yaml"
    path.write_text(yaml.safe_dump(data))
    return cfg, path


def test_cli_component_commands_and_report(tmp_path, capsys):
    from hft.cli import main

    cfg, path = write_config(tmp_path)
    write_raw(cfg.ingest.raw_dir, DAY, good_day())
    assert main(["ingest", "convert", "--config", str(path), "--date", "2025-05-01"]) == 0
    assert main(["ingest", "verify", "--config", str(path), "--date", "2025-05-01"]) == 0
    assert main(["ingest", "cleanup", "--config", str(path), "--dry-run"]) == 0
    assert (cfg.ingest.raw_dir / raw_name(DAY)).exists()
    capsys.readouterr()
    assert main(["ingest", "report", "--config", str(path)]) == 0
    line = capsys.readouterr().out.splitlines()[1]
    assert line.startswith("2025-05-01  x  x  x   -")
    assert main(["ingest", "cleanup", "--config", str(path)]) == 0
    assert not (cfg.ingest.raw_dir / raw_name(DAY)).exists()
    runs = [p for p in (cfg.run.data_root / "runs").iterdir() if not p.is_symlink()]
    assert len(runs) == 4  # every execution except the read-only report is a tracked run


def test_cli_rejects_a_day_outside_the_period(tmp_path, capsys):
    from hft.cli import main

    _, path = write_config(tmp_path)
    assert main(["ingest", "convert", "--config", str(path), "--date", "2025-04-30"]) == 2
    assert "outside the configured period" in capsys.readouterr().err


def test_cli_needs_an_ingest_section(tmp_path, capsys):
    from hft.cli import main

    _, path = write_config(tmp_path, with_ingest=False)
    assert main(["ingest", "run", "--config", str(path)]) == 2
    assert "ingest" in capsys.readouterr().err


def test_cli_failed_conversion_exits_1(tmp_path):
    from lob_factory import ASKS10, BIDS10, delta, snap

    from hft.cli import main

    cfg, path = write_config(tmp_path)
    write_raw(
        cfg.ingest.raw_dir, DAY, [snap(600, 10, BIDS10, ASKS10), delta(800, 11, [("200", "1")])]
    )
    assert main(["ingest", "convert", "--config", str(path), "--date", "2025-05-01"]) == 1
