"""The base of every config section and shared validation helpers."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Section(BaseModel):
    """Base for every config section: immutable, unknown keys rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def absolute(value: Path) -> Path:
    return value.expanduser().absolute()


def distinct_non_negative(name: str, values: tuple[float, ...]) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} is empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} has duplicates: {list(values)}")
    if any(v < 0 for v in values):
        raise ValueError(f"{name} has a negative value: {list(values)}")
    return values
