"""The `ingest` section: which order book days to fetch, how to rebuild them, where to keep them."""

from datetime import date
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from hft.sections.base import Section, absolute

Severity = Literal["warn", "fail"]


class DownloadConfig(Section):
    base_url: str
    workers: int = Field(ge=1)
    max_raw_days: int = Field(ge=1)
    retries: int = Field(ge=0)
    backoff_s: float = Field(gt=0)
    timeout_s: float = Field(gt=0)


class ChecksConfig(Section):
    """Severity of each per-day integrity check (docs/project/data-download.md)."""

    crossed_book: Severity
    thin_side: Severity
    nonpositive: Severity
    gap: Severity
    delete_missing: Severity
    snapshot_mismatch: Severity


class IngestConfig(Section):
    source: Literal["bybit"]
    market: Literal["spot"]
    symbol: str
    source_depth: int = Field(ge=1)
    start: date
    end: date
    raw_dir: Path
    levels: int = Field(ge=1)
    clock: Literal["ts", "cts"]
    gap_max_s: float = Field(gt=0)
    min_free_disk_gb: float = Field(ge=0)
    delete_raw: bool
    download: DownloadConfig
    checks: ChecksConfig

    @field_validator("raw_dir")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return absolute(value)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.end < self.start:
            raise ValueError(f"end {self.end} is before start {self.start}")
        if self.levels > self.source_depth:
            raise ValueError(f"levels {self.levels} exceed source_depth {self.source_depth}")
        return self
