"""The `bench_chunks` section: the chunked-shuffle measurement (`hft bench-chunks`, ADR 0005 A7).

A training epoch shuffled within chunks of days instead of globally (the decision-29 fallback),
read by three strategies: `memmap` (the dataset's memmaps; the OS manages the page cache),
`preload` (each chunk's days read into RAM first) and `prefetch` (the next chunk read by a
background thread while the current one is consumed). Every combination of repetition × chunk
size × input × strategy is one setting, measured in a process of its own over `chunks` consecutive
chunks of randomly drawn training days.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from hft.sections.base import Section
from hft.sections.bench_data import BenchInput

Strategy = Literal["memmap", "preload", "prefetch"]


def _distinct(name: str, values: tuple) -> None:
    if not values:
        raise ValueError(f"{name} is empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} has duplicates: {list(values)}")


class BenchChunksConfig(Section):
    split: Literal["train"]  # the training access pattern; never val or test for a measurement
    window: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    chunk_days: tuple[int, ...]
    chunks: int = Field(ge=3)  # at least three consecutive chunks, so prefetching can show
    repetitions: int = Field(ge=1)
    strategies: tuple[Strategy, ...]
    inputs: tuple[BenchInput, ...]
    memory_budget_gb: float = Field(gt=0)  # chunk data held in RAM at once (prefetch: two chunks)

    @model_validator(mode="after")
    def _lists(self) -> Self:
        _distinct("chunk_days", self.chunk_days)
        if any(c < 1 for c in self.chunk_days):
            raise ValueError(f"chunk_days must be positive: {list(self.chunk_days)}")
        _distinct("strategies", self.strategies)
        if not self.inputs:
            raise ValueError("inputs is empty")
        return self
