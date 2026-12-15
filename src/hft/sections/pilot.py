"""The `pilot` section: lookback against resolution, before the ablation (ADR 0006 A1–A5).

Four DeepLOBs on E0, a 2 x 2 design: A and B see about 20 s, C and D about 5 minutes; A and C take
every 200 ms row, B and D one row every 3 s. Everything else is the same for all four: the decision
points (every one needs `history_rows` continuous rows), the batches and their order, the initial
weights of a seed, the optimiser and the number of updates.

- `train_stride`, `val_stride`: grid steps between two decision points; `final_val_stride`: the
  denser points of the last epoch, which the clusters need.
- `epochs`: a fixed number, without early stopping, so every variant gets the same updates.
- `max_hours`: no further seed is started when the slowest seed so far would not fit any more.
- `rehearsal_steps`: training steps per variant of `--rehearse`, which times the plan.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from hft.sections.base import Section

VARIANTS = ("A", "B", "C", "D")


class Variant(Section):
    window: int = Field(ge=1)
    row_step: int = Field(ge=1)


class PilotConfig(Section):
    variants: dict[Literal["A", "B", "C", "D"], Variant]
    history_rows: int = Field(ge=1)
    device: Literal["auto", "cpu", "mps"]
    compile: bool
    seeds: tuple[int, ...]
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    train_stride: int = Field(ge=1)
    train_chunk_days: int = Field(ge=1)
    val_stride: int = Field(ge=1)
    final_val_stride: int = Field(ge=1)
    max_hours: float = Field(gt=0)
    rehearsal_steps: int = Field(ge=2)

    @model_validator(mode="after")
    def _valid(self) -> Self:
        if tuple(sorted(self.variants)) != VARIANTS:
            raise ValueError(
                f"the pilot needs the variants {VARIANTS}, got {sorted(self.variants)}"
            )
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError(f"seeds must be distinct and not negative: {list(self.seeds)}")
        if self.val_stride % self.final_val_stride:
            raise ValueError(
                f"val_stride ({self.val_stride}) must be a multiple of final_val_stride "
                f"({self.final_val_stride}), so that every epoch is scored on common points"
            )
        return self
