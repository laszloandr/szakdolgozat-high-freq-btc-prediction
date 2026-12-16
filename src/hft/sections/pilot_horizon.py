"""The `pilot_horizon` section: how far ahead the book tells the direction (ADR 0007).

One of the window pilot's inputs is trained anew for every horizon, with the `pilot` section's
training settings and seeds, and compared with signals that need no network.

- `horizons`: each with its own threshold, so that the three classes stay about equally frequent;
  the thresholds come from train days.
- `variant`: the window pilot's input that is trained.
- `flow_s`: the trailing time over which `net_ofi` and `net_ofi_deep` are averaged as single
  signals; the flow of one 200 ms step is mostly zero.
- `logistic_s`: trailing times over which the logistic regression sees the mean of each of the six
  auxiliary features; one grid step is the last row itself.
- `top_share`: the share of points a trader would act on. The cut-off comes from earlier days.
- `relative`: puts every score on a scale of its own past: minus the median of the previous
  `history_days` days, over their median absolute deviation. `vote_min` is the size of a vote in the
  clusters on that scale, `clip` the largest weight of one point.
- `max_hours`: no further seed is started that would not fit.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from hft.sections.base import Section


class Horizon(Section):
    horizon_s: float = Field(gt=0)
    threshold_bps: float = Field(ge=0)

    @property
    def name(self) -> str:
        return f"{self.horizon_s:g}s"


class Relative(Section):
    history_days: int = Field(ge=1)
    vote_min: float = Field(gt=0)
    clip: float = Field(gt=0)

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.clip < self.vote_min:
            raise ValueError(f"clip ({self.clip}) is below vote_min ({self.vote_min})")
        return self


class PilotHorizonConfig(Section):
    variant: Literal["A", "B", "C", "D"]
    horizons: tuple[Horizon, ...]
    flow_s: float = Field(gt=0)
    logistic_s: tuple[float, ...]
    top_share: float = Field(gt=0, lt=1)
    relative: Relative
    max_hours: float = Field(gt=0)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        for name, x in (
            ("horizons", [h.horizon_s for h in self.horizons]),
            ("logistic_s", list(self.logistic_s)),
        ):
            if not x or sorted(set(x)) != x:
                raise ValueError(f"{name} must be distinct, ascending and not empty: {x}")
        if min(self.logistic_s) <= 0:
            raise ValueError(f"logistic_s must be positive: {list(self.logistic_s)}")
        return self
