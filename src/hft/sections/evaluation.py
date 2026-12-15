"""The `evaluation` section: what counts as a good prediction (ADR 0006 A6–A9).

Applied to stored probabilities after training, so a change here never needs a model retrained.

- `utility`, `utility_lenient`: the value of a decision given what happened, relative to a correct
  directional signal. `utility` follows the measured economics; the lenient one shows how much a
  conclusion depends on it.
- `cost_bps`: the round-trip fee taken from each signal's realised move (ADR 0003 A5).
- `coverage_levels`: shares of the most confident points at which models are compared.
- `clusters`: the causal aggregation of predictions and the rule that opens and closes a cluster.
- `gate`: what a model must reach before it may be called successful. `null_metrics`: the cluster
  metrics that must beat the shuffled-days null; `equal_coverage`: whether the signals must also be
  more precise than as many of each baseline's strongest points.
- `comparison`: the paired block bootstrap over days and the shuffled-days null; `seed_noise`:
  whether a verdict also needs the t-interval over the seeds to exclude zero.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from hft.sections.base import Section


class Utility(Section):
    correct: float = Field(gt=0)  # UP or DOWN, and it came
    missed: float = Field(le=0)  # FLAT, but a move came
    false_signal: float = Field(le=0)  # UP or DOWN, but nothing came
    opposite: float = Field(le=0)  # UP or DOWN, and the other came

    @model_validator(mode="after")
    def _order(self) -> Self:
        if not self.missed >= self.false_signal >= self.opposite:
            raise ValueError(
                "a missed move may not cost more than a false signal, nor a false signal more than "
                f"the opposite direction: {self.missed}, {self.false_signal}, {self.opposite}"
            )
        return self


class ClusterRule(Section):
    scales_s: tuple[int, ...]  # lengths of the trailing window
    primary_scale_s: int  # the scale the gate reads, fixed before any result
    vote_min: float = Field(ge=0, lt=1)  # |P(UP) - P(DOWN)| below this is no vote
    open_agree: float = Field(gt=0.5, le=1)
    open_oppose: float = Field(ge=0, lt=0.5)
    close_agree: float = Field(ge=0, lt=1)
    close_oppose: float = Field(gt=0, le=1)
    episode_gap_s: int = Field(ge=0)  # interruptions joined within a true directional episode

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.scales_s or len(set(self.scales_s)) != len(self.scales_s):
            raise ValueError(f"scales_s must be distinct and not empty: {list(self.scales_s)}")
        if min(self.scales_s) < 1:
            raise ValueError(f"scales_s must be positive: {list(self.scales_s)}")
        if self.primary_scale_s not in self.scales_s:
            raise ValueError(f"primary_scale_s {self.primary_scale_s} is not one of scales_s")
        if self.close_agree > self.open_agree or self.close_oppose < self.open_oppose:
            raise ValueError("an open cluster must tolerate at least what opening one allows")
        return self


class Gate(Section):
    min_coverage: float = Field(gt=0, lt=1)
    min_days: int = Field(ge=1)
    null_alpha: float = Field(gt=0, lt=1)
    null_metrics: tuple[Literal["precision", "hit_rate", "utility"], ...] = Field(min_length=1)
    equal_coverage: bool


class Comparison(Section):
    block_days: int = Field(ge=1)
    confidence: float = Field(gt=0.5, lt=1)
    samples: int = Field(ge=100)
    permutations: int = Field(ge=20)
    seed: int = Field(ge=0)
    seed_noise: bool


class EvaluationConfig(Section):
    utility: Utility
    utility_lenient: Utility
    cost_bps: float = Field(ge=0)
    coverage_levels: tuple[float, ...]
    calibration_bins: int = Field(ge=2)
    clusters: ClusterRule
    gate: Gate
    comparison: Comparison

    @model_validator(mode="after")
    def _levels(self) -> Self:
        if not self.coverage_levels or any(not 0 < c <= 1 for c in self.coverage_levels):
            raise ValueError(f"coverage_levels must lie in (0, 1]: {list(self.coverage_levels)}")
        return self
