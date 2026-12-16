"""Paths and per-day manifest of the order book store.

    <data_root>/lob/<source>-<market>-<symbol>/YYYY-MM-DD.parquet
    <data_root>/lob/<source>-<market>-<symbol>/_manifest/YYYY-MM-DD.json
    <raw_dir>/YYYY-MM-DD_<SYMBOL>_ob<DEPTH>.data.zip   (or .data, as saved by a browser)

The manifest file of a day is the single source of truth for what happened to it: where its raw
file came from and its checksum, the conversion results, and the time and run of each phase.
"""

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from hft.config import IngestConfig
from hft.data import bybit
from hft.runner.record import write_json

PHASES = ("downloaded", "converted", "verified", "raw_deleted")


class PeriodError(ValueError):
    """A day outside the configured period was requested."""


class Store:
    def __init__(self, data_root: Path, cfg: IngestConfig) -> None:
        self.cfg = cfg
        self.out_dir = data_root / "lob" / f"{cfg.source}-{cfg.market}-{cfg.symbol}"
        self.manifest_dir = self.out_dir / "_manifest"

    def days(self) -> list[date]:
        n = (self.cfg.end - self.cfg.start).days + 1
        return [self.cfg.start + timedelta(days=i) for i in range(n)]

    def check_day(self, day: date) -> None:
        if not self.cfg.start <= day <= self.cfg.end:
            raise PeriodError(
                f"{day} is outside the configured period {self.cfg.start} .. {self.cfg.end}"
            )

    def parquet(self, day: date) -> Path:
        return self.out_dir / f"{day:%Y-%m-%d}.parquet"

    def manifest_path(self, day: date) -> Path:
        return self.manifest_dir / f"{day:%Y-%m-%d}.json"

    def raw_paths(self, day: date) -> tuple[Path, Path]:
        """The only names a raw file of `day` may have: zipped first, then unzipped."""
        c = self.cfg
        return tuple(
            c.raw_dir / bybit.raw_name(day, c.symbol, c.depth_on(day), zipped=z)
            for z in (True, False)
        )

    def find_raw(self, day: date) -> Path | None:
        return next((p for p in self.raw_paths(day) if p.exists() or p.is_symlink()), None)

    def load(self, day: date) -> dict[str, Any] | None:
        path = self.manifest_path(day)
        return json.loads(path.read_text()) if path.is_file() else None

    def save(self, day: date, record: dict[str, Any]) -> None:
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.manifest_path(day), record)

    def record(self, day: date) -> dict[str, Any]:
        """The day's manifest record, or a fresh one."""
        return self.load(day) or {
            "day": day.isoformat(),
            "source": None,
            "raw": None,
            "conversion": None,
            "verification": None,
            "status": {**dict.fromkeys(PHASES), "failed": None},
            "runs": {},
        }

    def is_done(self, day: date) -> bool:
        rec = self.load(day)
        return bool(
            rec
            and rec["status"]["verified"]
            and not rec["status"]["failed"]
            and self.parquet(day).is_file()
        )
