"""The `run` section: how and where a run executes. Not part of any stage's cache key."""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from hft.sections.base import Section, absolute


class RunConfig(Section):
    name: str
    seed: int = Field(ge=0)  # numpy's SeedSequence refuses negative seeds
    data_root: Path
    device: Literal["auto", "cpu", "mps"]
    provisional: bool = False

    @field_validator("data_root")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return absolute(value)
