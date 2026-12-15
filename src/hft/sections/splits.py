"""The `splits` section: chronological date ranges (inclusive) and the embargo (ADR 0002 A12)."""

from datetime import date
from typing import Self

from pydantic import Field, model_validator

from hft.sections.base import Section

DateRange = tuple[date, date]


class SplitsConfig(Section):
    embargo_days: int = Field(ge=0)
    warmup: DateRange
    train: DateRange
    val: DateRange
    test: DateRange

    @model_validator(mode="after")
    def _chronological(self) -> Self:
        ranges = [
            ("warmup", self.warmup),
            ("train", self.train),
            ("val", self.val),
            ("test", self.test),
        ]
        for name, (a, b) in ranges:
            if b < a:
                raise ValueError(f"{name}: end {b} is before start {a}")
        if (self.train[0] - self.warmup[1]).days != 1:
            raise ValueError("train must start the day after warm-up ends")
        for (n1, r1), (n2, r2) in zip(ranges[1:], ranges[2:], strict=False):
            gap = (r2[0] - r1[1]).days - 1
            if gap < self.embargo_days:
                raise ValueError(
                    f"{n2} starts {gap} day(s) after {n1} ends; the embargo is "
                    f"{self.embargo_days} day(s)"
                )
        return self
