"""The `label_evidence` section: candidates for the phase-4 gate (ADR 0003 A1, A2, C3, C5).

Horizons are durations in seconds; thresholds and cost levels are in bps of the mid.
"""

from typing import Self

from pydantic import model_validator

from hft.sections.base import Section, distinct_non_negative


class LabelEvidenceConfig(Section):
    horizons_s: tuple[float, ...]
    thresholds_bps: tuple[float, ...]
    cost_levels_bps: tuple[float, ...]

    @model_validator(mode="after")
    def _lists(self) -> Self:
        distinct_non_negative("horizons_s", self.horizons_s)
        distinct_non_negative("thresholds_bps", self.thresholds_bps)
        distinct_non_negative("cost_levels_bps", self.cost_levels_bps)
        if any(c == 0 for c in self.cost_levels_bps):
            raise ValueError("cost_levels_bps must be positive")
        return self
