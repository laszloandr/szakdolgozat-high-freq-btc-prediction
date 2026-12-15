"""The `features` section: the 200 ms grid cache and per-day statistics (ADR 0002)."""

from datetime import date
from typing import Self

from pydantic import Field, model_validator

from hft.sections.base import Section


class FeaturesConfig(Section):
    book: str  # store directory under <data_root>/lob/
    start: date
    end: date
    grid_ms: int = Field(gt=0)
    depth: int = Field(ge=1)
    gap_max_s: float = Field(gt=0)
    norm_days: int = Field(ge=1)
    tick: float = Field(gt=0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.end < self.start:
            raise ValueError(f"end {self.end} is before start {self.start}")
        scale = round(1 / self.tick)
        if scale < 1 or abs(1 / self.tick - scale) > 1e-9:
            raise ValueError(f"tick {self.tick} must be 1 / integer")
        if abs(self.gap_max_s * 1000 - round(self.gap_max_s * 1000)) > 1e-9:
            raise ValueError(f"gap_max_s {self.gap_max_s} must be whole milliseconds")
        return self

    @property
    def gap_max_ms(self) -> int:
        return round(self.gap_max_s * 1000)
