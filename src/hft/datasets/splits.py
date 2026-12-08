"""Chronological splits from config and the test guard (D4; minimal version, phase 3).

Days between the configured ranges are embargo days and belong to no split. Only
`hft eval --final` may pass `allow_test=True`.
"""

from datetime import date, timedelta
from enum import Enum

from hft.config import SplitsConfig


class Split(Enum):
    WARMUP = "warmup"
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class TestSplitError(PermissionError):
    """The test split was requested outside the final evaluation."""

    __test__ = False  # not a pytest test class despite the name


def _range(cfg: SplitsConfig, split: Split) -> tuple[date, date]:
    return getattr(cfg, split.value)


def days(cfg: SplitsConfig, split: Split, *, allow_test: bool = False) -> list[date]:
    """Every day of a split, in order. Raises for the test split unless `allow_test`."""
    if split is Split.TEST and not allow_test:
        raise TestSplitError("the test split is read only by `hft eval --final`")
    start, end = _range(cfg, split)
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def split_of(cfg: SplitsConfig, day: date) -> Split | None:
    """The split a day belongs to, or None for an embargo day or a day outside every split."""
    for split in Split:
        start, end = _range(cfg, split)
        if start <= day <= end:
            return split
    return None
