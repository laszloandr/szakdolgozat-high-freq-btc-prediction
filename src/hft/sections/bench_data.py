"""The `bench_data` section: the data-path throughput measurement (`hft bench-data`, ADR 0005 A6).

Every combination of window × batch size × order × input is one setting, measured over `batches`
batches in a process of its own. Both orders read the same decision points (the training stride
with the epoch-0 offset), so the comparison isolates the effect of shuffling.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from hft.sections.base import Section
from hft.sections.dataset import check_input

Order = Literal["sequential", "shuffled"]


class BenchInput(Section):
    price: str
    volume: str
    aux: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _valid(self) -> Self:
        check_input(self.price, self.volume, self.aux)
        return self


def _distinct_positive(name: str, values: tuple) -> None:
    if not values:
        raise ValueError(f"{name} is empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} has duplicates: {list(values)}")
    if any(v < 1 for v in values if isinstance(v, int)):
        raise ValueError(f"{name} must be positive: {list(values)}")


class BenchDataConfig(Section):
    split: Literal["train"]  # the training access pattern; never val or test for a measurement
    windows: tuple[int, ...]
    batch_sizes: tuple[int, ...]
    orders: tuple[Order, ...]
    inputs: tuple[BenchInput, ...]
    batches: int = Field(ge=1)

    @model_validator(mode="after")
    def _lists(self) -> Self:
        _distinct_positive("windows", self.windows)
        _distinct_positive("batch_sizes", self.batch_sizes)
        _distinct_positive("orders", self.orders)
        if not self.inputs:
            raise ValueError("inputs is empty")
        return self
