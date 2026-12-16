"""The `ingest` section: which order book days to fetch, how to rebuild them, where to keep them."""

from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self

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


class DepthFrom(Section):
    """The depth the archive publishes from `start` on, until the next entry."""

    start: date
    depth: int = Field(ge=1)


class IngestConfig(Section):
    """`source_depth` is the levels per side in the archive, part of the raw file name: one number,
    or a dated list when the archive changed it within the period."""

    source: Literal["bybit"]
    market: Literal["spot", "linear"]
    symbol: str
    source_depth: Annotated[int, Field(ge=1)] | tuple[DepthFrom, ...]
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
        periods = self.source_depth
        if isinstance(periods, int):
            smallest = periods
        else:
            if not periods:
                raise ValueError("source_depth is empty")
            starts = [p.start for p in periods]
            if any(b <= a for a, b in pairwise(starts)):
                raise ValueError("the start dates of source_depth must be increasing")
            if self.start < starts[0]:
                raise ValueError(f"start {self.start} is before source_depth begins ({starts[0]})")
            smallest = min(p.depth for p in periods)
        if self.levels > smallest:
            raise ValueError(f"levels {self.levels} exceed source_depth {smallest}")
        return self

    def depth_on(self, day: date) -> int:
        """The archive's depth on `day`."""
        if isinstance(self.source_depth, int):
            return self.source_depth
        return [p.depth for p in self.source_depth if p.start <= day][-1]
