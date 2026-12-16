"""The `dataset` section: how samples are read (phase 5; ADR 0002 B10, ADR 0003 A3, ADR 0005).

- `window`: `W`, grid steps of input history (decision 20, 2026-12-14: 1500 in the real config). A
  modelling choice, not an architectural one: the caches and the row normalisation do not depend
  on it.
- `row_step`: grid steps between two rows of a window (ADR 0006 A2): 1 takes every 200 ms row, 15
  one row every 3 s. The rows are snapshots, not averages, so their normalisation is unchanged.
  Auxiliary columns need 1: they hold changes per grid step, which would have to be summed between
  two rows and would need statistics of their own.
- `history_rows`: consecutive rows of one block required up to and including a decision point; by
  default the rows the window spans. A longer history gives configurations with different windows
  the same decision points (ADR 0006 A2).
- `train_stride`: decision points used per training epoch (decision 7 and 19).
- `train_chunk_days`: the largest chunk of train days read into RAM together and shuffled within
  (decision 29 as amended, ADR 0005 A8: 64); an epoch's days are split into ceil(n / this) chunks
  as evenly as possible.
- `threads`, `queue_depth`: batch preparation (decision 32, ADR 0005 A9): `threads` threads share
  the loaded chunk, 0 prepares every batch in the calling thread; at most `queue_depth` batches are
  submitted and not yet handed out, more than `threads` so no thread idles. Developer 2026-12-15:
  4 and 8 as phase 6's starting values, from run `20261214T232441Z-b26595`; the phase-6 timing
  confirms them. Read by the phase-6 timing and the phase-7 trainer.
- `price`, `volume`, `aux`: the experiment's input configuration (ADR 0002 B5–B7, B10); `aux` is a
  subset of the model auxiliary columns in schema order, `()` is the original DeepLOB.
- `sigma_floor`: the σ floor of every model auxiliary column in its own unit (decision 15, ADR 0002
  A18/A19); always all of them, whatever `aux` selects (ADR 0005 A4).
"""

from typing import Self

from pydantic import Field, model_validator

from hft.features.represent import DIAGNOSTIC_AUX, MODEL_AUX, PRICE_REPRS, VOLUME_REPRS
from hft.sections.base import Section


def check_input(price: str, volume: str, aux: tuple[str, ...]) -> None:
    """One input configuration (price, volume, aux): known names, aux valid and in schema order."""
    if price not in PRICE_REPRS:
        raise ValueError(f"price {price!r} is not one of {PRICE_REPRS}")
    if volume not in VOLUME_REPRS:
        raise ValueError(f"volume {volume!r} is not one of {VOLUME_REPRS}")
    for name in aux:
        if name in DIAGNOSTIC_AUX:
            raise ValueError(f"aux {name!r} is a diagnostic, never a model input (ADR 0002 A16)")
        if name not in MODEL_AUX:
            raise ValueError(f"aux {name!r} is unknown; one of {MODEL_AUX}")
    if len(set(aux)) != len(aux):
        raise ValueError(f"aux has a duplicate: {list(aux)}")
    if list(aux) != sorted(aux, key=MODEL_AUX.index):
        raise ValueError(f"aux must be in schema order {MODEL_AUX}, got {list(aux)}")


class DatasetConfig(Section):
    window: int = Field(ge=1)
    row_step: int = Field(default=1, ge=1)
    history_rows: int | None = Field(default=None, ge=1)
    train_stride: int = Field(ge=1)
    train_chunk_days: int = Field(ge=1)
    threads: int = Field(ge=0)
    queue_depth: int = Field(ge=1)
    price: str
    volume: str
    aux: tuple[str, ...] = ()
    sigma_floor: dict[str, float]

    @property
    def span(self) -> int:
        """Grid rows from a window's first row to its last, both included."""
        return (self.window - 1) * self.row_step + 1

    @property
    def history(self) -> int:
        """Consecutive rows a decision point needs, itself included."""
        return self.span if self.history_rows is None else self.history_rows

    @model_validator(mode="after")
    def _valid(self) -> Self:
        check_input(self.price, self.volume, self.aux)
        if self.history < self.span:
            raise ValueError(
                f"history_rows ({self.history_rows}) is shorter than the {self.span} rows a window "
                f"of {self.window} rows with row_step {self.row_step} spans"
            )
        if self.row_step > 1 and self.aux:
            raise ValueError(
                f"aux {list(self.aux)} needs row_step 1 (got {self.row_step}): the columns hold "
                "changes per grid step and are not summed between rows"
            )
        if self.threads and self.queue_depth <= self.threads:
            raise ValueError(
                f"queue_depth ({self.queue_depth}) must exceed the thread count ({self.threads}): "
                "while the consumer holds one batch, queue_depth - 1 are in flight"
            )
        missing = [c for c in MODEL_AUX if c not in self.sigma_floor]
        extra = [c for c in self.sigma_floor if c not in MODEL_AUX]
        if missing or extra:
            raise ValueError(
                f"sigma_floor needs exactly the model auxiliary columns {MODEL_AUX}; "
                f"missing {missing}, unknown {extra}"
            )
        bad = {c: v for c, v in self.sigma_floor.items() if not v > 0}
        if bad:
            raise ValueError(f"sigma_floor values must be positive: {bad}")
        return self
