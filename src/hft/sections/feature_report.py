"""The `feature_report` section; a section of its own, so a change never rebuilds the cache."""

from datetime import date

from hft.sections.base import Section


class FeatureReportConfig(Section):
    # First day of Bybit's 100 ms publication on spot (ADR 0001). None: the publication rate is the
    # same on every day (the perpetual, ADR 0009), so the reports have one group, `all`.
    regime_switch: date | None = None
