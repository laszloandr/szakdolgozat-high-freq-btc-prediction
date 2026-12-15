"""The `labels` section: one horizon and one threshold, set at the phase-4 gate (ADR 0003 A6)."""

from pydantic import Field

from hft.sections.base import Section


class LabelsConfig(Section):
    horizon_s: float
    threshold_bps: float = Field(ge=0)
