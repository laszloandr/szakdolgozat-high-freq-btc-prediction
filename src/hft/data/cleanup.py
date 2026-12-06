"""Delete raw day files, but only when it is provably safe.

A raw file is deleted only if every one of these holds:
- the day's manifest lists it, under one of the two names a raw file of that day may have;
- it is a regular file (not a symlink) directly inside the configured raw directory;
- the day is recorded as converted and verified, with no recorded failure;
- its sha256 equals the checksum recorded when it was converted;
- the day's Parquet re-opens and passes verification again;
- deletion is switched on in the configuration, and this is not a dry run.

Nothing is ever deleted by pattern. Files in the raw directory that no manifest lists are reported,
never touched.
"""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from hft.data.convert import file_digest
from hft.data.store import Store
from hft.data.verify import verify_day
from hft.runner.record import now


@dataclass(frozen=True)
class Outcome:
    day: date
    action: str  # deleted | would_delete | refused | disabled | nothing
    reason: str
    path: str | None = None


@dataclass
class CleanupReport:
    outcomes: list[Outcome] = field(default_factory=list)
    unlisted: list[Path] = field(default_factory=list)


def _refusal(store: Store, day: date, rec: dict, path: Path) -> str | None:
    status = rec["status"]
    if not (status["converted"] and status["verified"]) or status["failed"]:
        return "the day is not recorded as converted and verified"
    raw_dir = store.cfg.raw_dir.resolve()
    if path.resolve().parent != raw_dir or path.parent.resolve() != raw_dir:
        return f"{path} is outside the raw directory {raw_dir}"
    if path not in store.raw_paths(day):
        return f"{path.name} is not a raw file name of {day}"
    if path.is_symlink():
        return f"{path} is a symlink"
    if not path.is_file():
        return f"{path} does not exist"
    _, sha256 = file_digest(path)
    if sha256 != rec["raw"]["sha256"]:
        return "checksum differs from the one recorded at conversion"
    problems = verify_day(store.parquet(day), rec["conversion"]["rows"], store.cfg.levels)
    if problems:
        return "the Parquet no longer verifies: " + "; ".join(problems)
    return None


def cleanup_day(store: Store, day: date, *, dry_run: bool, run_id: str | None = None) -> Outcome:
    store.check_day(day)
    rec = store.load(day)
    if rec is None or rec["raw"] is None:
        return Outcome(day, "nothing", "no manifest entry lists a raw file for this day")
    path = Path(rec["raw"]["path"])
    if rec["status"]["raw_deleted"]:
        return Outcome(day, "nothing", "raw file already deleted", str(path))
    reason = _refusal(store, day, rec, path)
    if reason:
        return Outcome(day, "refused", reason, str(path))
    if not store.cfg.delete_raw:
        return Outcome(day, "disabled", "delete_raw is false in the configuration", str(path))
    if dry_run:
        return Outcome(day, "would_delete", "verified; dry run", str(path))
    path.unlink()
    rec["status"]["raw_deleted"] = now()
    rec["runs"]["raw_deleted"] = run_id
    store.save(day, rec)
    return Outcome(day, "deleted", "verified", str(path))


def cleanup_all(store: Store, *, dry_run: bool, run_id: str | None = None) -> CleanupReport:
    """Apply `cleanup_day` to every configured day; list raw-directory files nobody accounts for."""
    report = CleanupReport()
    listed: set[Path] = set()
    for day in store.days():
        outcome = cleanup_day(store, day, dry_run=dry_run, run_id=run_id)
        if outcome.action != "nothing":
            report.outcomes.append(outcome)
        rec = store.load(day)
        if rec and rec["raw"] and not rec["status"]["raw_deleted"]:
            listed.add(Path(rec["raw"]["path"]))
    raw_dir = store.cfg.raw_dir
    if raw_dir.is_dir():
        report.unlisted = sorted(p for p in raw_dir.iterdir() if p not in listed)
    return report
