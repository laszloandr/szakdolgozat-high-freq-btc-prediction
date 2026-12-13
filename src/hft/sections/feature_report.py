"""The `feature_report` section; a section of its own, so a change never rebuilds the cache."""

from datetime import date

from hft.sections.base import Section


class FeatureReportConfig(Section):
    regime_switch: date  # first day of Bybit's 100 ms publication regime (ADR 0001)
