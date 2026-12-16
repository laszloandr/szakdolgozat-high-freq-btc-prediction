"""`hft ingest`: download → convert → verify → cleanup, one day at a time, as one tracked run.

The three components are separate and individually runnable (`download_step`, `convert_step` +
`verify_step`, `hft.data.cleanup.cleanup_day`). `run_ingest` chains them per day in date order.
Downloads run ahead in a small thread pool, but at most `download.max_raw_days` downloaded,
not-yet-processed raw files exist at any moment, so the period is never fetched up front.

Rerunning continues where it stopped: a day whose manifest says verified (and whose Parquet exists)
is not touched again; a day that failed is retried; a raw file that is already present (for example
saved by a browser) is used instead of downloading it.
"""

import hashlib
import os
import re
import resource
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from hft.config import Config, ConfigError, IngestConfig
from hft.data import bybit
from hft.data.cleanup import CleanupReport, Outcome, cleanup_all, cleanup_day
from hft.data.convert import convert_day
from hft.data.store import Store
from hft.data.verify import verify_day
from hft.runner.record import OpenRun, finish_run, now, start_run

Fetch = Callable[..., Any]  # urllib.request.urlopen(url, timeout=...) or a test double
_CHUNK = 1 << 20
_PLAIN_ETAG = re.compile(r"^[0-9a-f]{32}$")
_GAPS = [
    "raw files come from an external service (Bybit's public archive); each day's identity is "
    "recorded as sha256 (and the server's MD5 etag) in its manifest",
    "raw files are deleted after verification; re-converting a day needs a new download",
]


class DownloadError(RuntimeError):
    """A day's raw file could not be obtained."""


class DayFailed(RuntimeError):
    """A day failed conversion or verification; its raw file is kept."""


@dataclass(frozen=True)
class IngestResult:
    run_id: str
    status: str
    run_dir: Path


def ingest_config(cfg: Config) -> IngestConfig:
    if cfg.ingest is None:
        raise ConfigError("the configuration has no 'ingest' section")
    return cfg.ingest


# --- download -------------------------------------------------------------------------------


def _fetch_to(part: Path, url: str, fetch: Fetch, timeout: float) -> tuple[str, str]:
    md5 = hashlib.md5()
    with fetch(url, timeout=timeout) as response, part.open("wb") as f:
        etag = (response.headers.get("etag") or "").strip('"')
        while chunk := response.read(_CHUNK):
            f.write(chunk)
            md5.update(chunk)
        f.flush()
        os.fsync(f.fileno())
    return etag, md5.hexdigest()


def download_step(
    store: Store, day: date, *, fetch: Fetch, sleep: Callable[[float], None], run_id: str | None
) -> dict[str, Any]:
    """Make the day's raw file present in the raw directory; download it only if it is missing.

    Writes `<name>.part` and renames it only after the body is complete and, when the server's
    etag is a plain MD5, matches it. Retries with exponential backoff; 404 is not retried.
    """
    store.check_day(day)
    cfg = store.cfg
    rec = store.record(day)
    existing = store.find_raw(day)
    if existing is not None:
        if rec["source"] is None:
            rec["source"] = {"kind": "local", "path": str(existing), "found_at": now()}
        rec["status"]["downloaded"] = rec["status"]["downloaded"] or now()
        store.save(day, rec)
        return rec

    url = bybit.day_url(cfg.download.base_url, cfg.market, cfg.symbol, day, cfg.depth_on(day))
    target = store.raw_paths(day)[0]
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    delay, attempts = cfg.download.backoff_s, 0
    while True:
        attempts += 1
        try:
            etag, md5 = _fetch_to(part, url, fetch, cfg.download.timeout_s)
            if _PLAIN_ETAG.match(etag) and md5 != etag:
                raise OSError(f"MD5 {md5} of the body does not match the etag {etag}")
            os.replace(part, target)
            break
        except urllib.error.HTTPError as exc:
            part.unlink(missing_ok=True)
            if exc.code == 404:
                raise DownloadError(f"{url}: 404, the day is not published") from exc
            error: Exception = exc
        except (urllib.error.URLError, OSError) as exc:  # TimeoutError is an OSError
            part.unlink(missing_ok=True)
            error = exc
        if attempts > cfg.download.retries:
            raise DownloadError(f"{url}: gave up after {attempts} attempts: {error}") from error
        sleep(delay)
        delay *= 2
    rec["source"] = {"kind": "download", "url": url, "etag": etag, "attempts": attempts}
    rec["status"]["downloaded"] = now()
    rec["runs"]["downloaded"] = run_id
    store.save(day, rec)
    return rec


# --- convert and verify ---------------------------------------------------------------------


def convert_step(store: Store, day: date, *, run_id: str | None) -> dict[str, Any]:
    """Rebuild the day from its raw file and record the outcome. A failed day keeps no Parquet."""
    store.check_day(day)
    rec = store.record(day)
    raw = store.find_raw(day)
    if raw is None:
        raise DayFailed(f"{day}: no raw file in {store.cfg.raw_dir}")
    if rec["source"] is None:  # present without a download: saved by a browser or copied in
        rec["source"] = {"kind": "local", "path": str(raw), "found_at": now()}
        rec["status"]["downloaded"] = now()
    out = store.parquet(day)
    result = convert_day(raw, out, day, store.cfg)
    rec["raw"] = result.pop("raw")
    passed = result.pop("passed")
    rec["conversion"] = {
        **result,
        "levels": store.cfg.levels,
        "parquet": str(out),
        "parquet_bytes": out.stat().st_size if passed else None,
    }
    rec["verification"] = None
    rec["status"].update(converted=now() if passed else None, verified=None, raw_deleted=None)
    rec["status"]["failed"] = None if passed else {"phase": "convert", "reason": result["error"]}
    rec["runs"]["converted"] = run_id
    if not passed:
        out.unlink(missing_ok=True)  # an older file would no longer match this manifest
    store.save(day, rec)
    return rec


def verify_step(store: Store, day: date, *, run_id: str | None) -> dict[str, Any]:
    """Re-open the day's Parquet and check it against the conversion record."""
    store.check_day(day)
    rec = store.load(day)
    if rec is None or not rec["status"]["converted"]:
        raise DayFailed(f"{day}: not converted")
    problems = verify_day(store.parquet(day), rec["conversion"]["rows"], store.cfg.levels)
    rec["verification"] = {"problems": problems, "at": now()}
    rec["status"]["verified"] = None if problems else now()
    rec["status"]["failed"] = (
        {"phase": "verify", "reason": "; ".join(problems)} if problems else None
    )
    rec["runs"]["verified"] = run_id
    store.save(day, rec)
    return rec


# --- the per-day loop -----------------------------------------------------------------------


def _free_bytes(path: Path, disk_free: Callable[[Path], int]) -> int:
    while not path.exists():
        path = path.parent
    return disk_free(path)


def _low_disk(cfg: Config, disk_free: Callable[[Path], int]) -> str | None:
    need = cfg.ingest.min_free_disk_gb * 1e9
    for path in (cfg.run.data_root, cfg.ingest.raw_dir):
        free = _free_bytes(path, disk_free)
        if free < need:
            return (
                f"free disk space at {path} is {free / 1e9:.1f} GB, below min_free_disk_gb "
                f"{cfg.ingest.min_free_disk_gb}"
            )
    return None


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 1)


def _input_ref(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "day": rec["day"],
        "path": rec["raw"]["path"],
        "bytes": rec["raw"]["bytes"],
        "sha256": rec["raw"]["sha256"],
        "source": rec["source"],
    }


def _process_day(
    store: Store,
    day: date,
    future: Future | None,
    run: OpenRun,
    fetch: Fetch,
    sleep: Callable[[float], None],
    cleanup_dry_run: bool,
) -> dict[str, Any]:
    entry: dict[str, Any] = {"day": day.isoformat(), "status": None, "error": None}
    started = time.monotonic()
    try:
        if future is not None:
            future.result()
        else:
            download_step(store, day, fetch=fetch, sleep=sleep, run_id=run.run_id)
        rec = convert_step(store, day, run_id=run.run_id)
        if rec["status"]["failed"]:
            raise DayFailed(f"conversion failed: {rec['status']['failed']['reason']}")
        rec = verify_step(store, day, run_id=run.run_id)
        if rec["status"]["failed"]:
            raise DayFailed(f"verification failed: {rec['status']['failed']['reason']}")
        outcome = cleanup_day(store, day, dry_run=cleanup_dry_run, run_id=run.run_id)
        conv = rec["conversion"]
        entry.update(
            status="done",
            rows=conv["rows"],
            rows_invalid=conv["rows_invalid"],
            segments=conv["segments"],
            warnings=conv["warnings"],
            violations=sorted(conv["violations"]),
            cleanup=outcome.action,
            cleanup_reason=outcome.reason,
        )
        run.record["inputs"].append(_input_ref(rec))
        run.log.info(
            "%s: %d rows (%d invalid), %d segment(s), warnings %s, raw %s",
            day,
            conv["rows"],
            conv["rows_invalid"],
            conv["segments"],
            conv["warnings"] or "none",
            outcome.action,
        )
    except (DownloadError, DayFailed) as exc:
        entry.update(status="failed", error=str(exc))
        rec = store.record(day)
        if not rec["status"]["failed"]:
            rec["status"]["failed"] = {"phase": "download", "reason": str(exc)}
            store.save(day, rec)
        run.log.error("%s: %s", day, exc)
    entry["duration_s"] = round(time.monotonic() - started, 1)
    return entry


def _loop(
    cfg: Config,
    store: Store,
    run: OpenRun,
    fetch: Fetch,
    sleep: Callable[[float], None],
    disk_free: Callable[[Path], int],
    cleanup_dry_run: bool,
) -> str:
    dl = cfg.ingest.download
    days = store.days()
    to_fetch = deque(d for d in days if not store.is_done(d) and store.find_raw(d) is None)
    futures: dict[date, Future] = {}
    failed = False
    with ThreadPoolExecutor(max_workers=dl.workers) as pool:

        def top_up() -> None:
            while to_fetch and len(futures) < dl.max_raw_days and not _low_disk(cfg, disk_free):
                day = to_fetch.popleft()
                futures[day] = pool.submit(
                    download_step, store, day, fetch=fetch, sleep=sleep, run_id=run.run_id
                )

        try:
            for day in days:
                if store.is_done(day):
                    outcome = cleanup_day(store, day, dry_run=cleanup_dry_run, run_id=run.run_id)
                    run.record["days"].append(
                        {
                            "day": day.isoformat(),
                            "status": "already_done",
                            "cleanup": outcome.action,
                        }
                    )
                    continue
                reason = _low_disk(cfg, disk_free)
                if reason:
                    run.record["stop_reason"] = reason
                    run.log.warning("stopping before %s: %s", day, reason)
                    return "stopped"
                top_up()
                if day in to_fetch:  # prefetch held back; fetch it now
                    to_fetch.remove(day)
                entry = _process_day(
                    store, day, futures.pop(day, None), run, fetch, sleep, cleanup_dry_run
                )
                failed |= entry["status"] == "failed"
                run.record["days"].append(entry)
                run.save()
        finally:
            for future in futures.values():
                future.cancel()
    return "failed" if failed else "succeeded"


def run_ingest(
    cfg: Config,
    *,
    cleanup_dry_run: bool = False,
    config_path: Path | None = None,
    argv: Sequence[str] | None = None,
    fetch: Fetch | None = None,
    sleep: Callable[[float], None] = time.sleep,
    disk_free: Callable[[Path], int] | None = None,
) -> IngestResult:
    """Run the whole per-day loop over the configured period as one tracked run."""
    icfg = ingest_config(cfg)
    store = Store(cfg.run.data_root, icfg)
    run = start_run(
        cfg,
        kind="ingest",
        pipeline=["download", "convert", "verify", "cleanup"],
        device=None,
        config_path=config_path,
        argv=argv,
        extra={
            "period": {"start": icfg.start.isoformat(), "end": icfg.end.isoformat()},
            "output_dir": str(store.out_dir),
            "raw_dir": str(icfg.raw_dir),
            "cleanup_dry_run": cleanup_dry_run,
            "days": [],
            "stop_reason": None,
            "peak_rss_mb": None,
        },
    )
    run.record["reproducibility_gaps"] += _GAPS
    run.log.info(
        "ingest %s .. %s into %s (raw %s)", icfg.start, icfg.end, store.out_dir, icfg.raw_dir
    )
    started = time.monotonic()
    status = "aborted"
    try:
        status = _loop(
            cfg,
            store,
            run,
            fetch or urllib.request.urlopen,
            sleep,
            disk_free or (lambda p: shutil.disk_usage(p).free),
            cleanup_dry_run,
        )
    finally:
        run.record["peak_rss_mb"] = _peak_rss_mb()
        finish_run(run, status, time.monotonic() - started)
    return IngestResult(run.run_id, status, run.run_dir)


# --- single components as tracked runs ------------------------------------------------------


def run_component(
    cfg: Config,
    component: str,
    *,
    day: date | None = None,
    dry_run: bool = False,
    config_path: Path | None = None,
    argv: Sequence[str] | None = None,
) -> IngestResult:
    """Run one component on its own (download, convert, verify for one day; cleanup for one day
    or the whole period) as a tracked run."""
    icfg = ingest_config(cfg)
    store = Store(cfg.run.data_root, icfg)
    if day is not None:
        store.check_day(day)
    run = start_run(
        cfg,
        kind="ingest",
        pipeline=[component],
        device=None,
        config_path=config_path,
        argv=argv,
        extra={"day": day.isoformat() if day else None, "dry_run": dry_run, "result": None},
    )
    run.record["reproducibility_gaps"] += _GAPS
    started = time.monotonic()
    status = "aborted"
    try:
        status, result = _component(store, component, day, dry_run, run)
        run.record["result"] = result
    finally:
        finish_run(run, status, time.monotonic() - started)
    return IngestResult(run.run_id, status, run.run_dir)


def _outcome(o: Outcome) -> dict[str, Any]:
    return {"day": o.day.isoformat(), "action": o.action, "reason": o.reason, "path": o.path}


def _component(
    store: Store, component: str, day: date | None, dry_run: bool, run: OpenRun
) -> tuple[str, Any]:
    log = run.log
    try:
        if component == "cleanup":
            if day is not None:
                report = CleanupReport(outcomes=[cleanup_day(store, day, dry_run=dry_run)])
            else:
                report = cleanup_all(store, dry_run=dry_run, run_id=run.run_id)
            for o in report.outcomes:
                log.info("%s: %s %s (%s)", o.day, o.action, o.path, o.reason)
            for p in report.unlisted:
                log.info("not listed by any manifest, left alone: %s", p)
            refused = any(o.action == "refused" for o in report.outcomes)
            return ("failed" if refused else "succeeded"), {
                "outcomes": [_outcome(o) for o in report.outcomes],
                "unlisted": [str(p) for p in report.unlisted],
            }
        if day is None:
            raise ValueError(f"{component} needs --date")
        if component == "download":
            rec = download_step(
                store, day, fetch=urllib.request.urlopen, sleep=time.sleep, run_id=run.run_id
            )
        elif component == "convert":
            rec = convert_step(store, day, run_id=run.run_id)
        elif component == "verify":
            rec = verify_step(store, day, run_id=run.run_id)
        else:
            raise ValueError(f"unknown component {component!r}")
    except (DownloadError, DayFailed) as exc:
        log.error("%s", exc)
        return "failed", {"error": str(exc)}
    failure = rec["status"]["failed"]
    log.info("%s %s: %s", component, day, failure or "ok")
    return ("failed" if failure else "succeeded"), {"status": rec["status"]}


# --- report ---------------------------------------------------------------------------------


def report_lines(store: Store) -> list[str]:
    """One line per configured day, from the manifests: phase status, rows and problems."""
    lines = ["day         dl conv ver del  rows       invalid  segments  notes"]
    for day in store.days():
        rec = store.load(day)
        if rec is None:
            lines.append(f"{day}  -  -    -   -")
            continue
        st = rec["status"]
        conv = rec["conversion"] or {}
        marks = "  ".join("x" if st[k] else "-" for k in ("downloaded", "converted", "verified"))
        notes = []
        if st["failed"]:
            notes.append(f"FAILED {st['failed']['phase']}: {st['failed']['reason']}")
        if conv.get("warnings"):
            notes.append("warn: " + ",".join(conv["warnings"]))
        if conv.get("violations"):
            notes.append("violations: " + ",".join(sorted(conv["violations"])))
        lines.append(
            f"{day}  {marks}   {'x' if st['raw_deleted'] else '-'}  "
            f"{conv.get('rows', ''):>9}  {conv.get('rows_invalid', ''):>8}  "
            f"{conv.get('segments', ''):>8}  {'; '.join(notes)}"
        )
    return lines
