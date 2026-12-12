"""The pipeline: a fixed, ordered list of stages (no DAG; local-pipeline-requirements.md §6).

Stages are added by the phases that implement them (docs/project/implementation-plan.md §3):
features → labels → train → eval → backtest → report. The `labels` stage joined at the phase-4 gate
(2026-12-12, ADR 0003 A6).
"""

from hft.features.report import FEATURE_REPORT
from hft.features.stage import FEATURES
from hft.labels.report import LABEL_REPORT
from hft.labels.stage import LABELS
from hft.runner import Stage

STAGES: tuple[Stage, ...] = (FEATURES, FEATURE_REPORT, LABEL_REPORT, LABELS)
