"""The `bench_threads` section: batch preparation on several threads (`hft bench-threads`,
ADR 0005 A9, decision 32).

The training data path of ADR 0005 A8 (chunks of preloaded days) with its batches prepared by a
pool of `threads` threads that share the loaded chunk, at most `queue_depth` batches in flight,
delivered in order. `inline_reference` adds a setting without the pool (the batches computed in
the calling thread), so the pool's own cost shows. Every repetition × input × setting runs in a
process of its own over the first `chunks` chunks of epoch `repetition`.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from hft.sections.base import Section
from hft.sections.bench_data import BenchInput


class BenchThreadsConfig(Section):
    split: Literal["train"]  # the training access pattern; never val or test for a measurement
    window: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    threads: tuple[int, ...]
    inline_reference: bool
    queue_depth: int = Field(ge=1)
    chunks: int = Field(ge=2)  # at least one chunk switch inside the clock
    repetitions: int = Field(ge=1)
    inputs: tuple[BenchInput, ...]

    @model_validator(mode="after")
    def _lists(self) -> Self:
        if not self.threads:
            raise ValueError("threads is empty")
        if len(set(self.threads)) != len(self.threads):
            raise ValueError(f"threads has duplicates: {list(self.threads)}")
        if any(t < 1 for t in self.threads):
            raise ValueError(f"threads must be positive: {list(self.threads)}")
        if 1 not in self.threads:
            raise ValueError("threads must include 1: speed-up and efficiency are against 1 thread")
        if self.queue_depth <= max(self.threads):
            raise ValueError(
                f"queue_depth ({self.queue_depth}) must exceed the largest thread count "
                f"({max(self.threads)}): while the consumer holds one batch, queue_depth - 1 are "
                "in flight, and fewer than the threads leaves some idle"
            )
        if not self.inputs:
            raise ValueError("inputs is empty")
        return self
