"""The pipeline: a fixed, ordered list of stages (no DAG; local-pipeline-requirements.md §6).

Stages are added by the phases that implement them (docs/project/implementation-plan.md §3):
features → labels → train → eval → backtest → report. The `labels` stage (`hft.labels.stage.LABELS`)
joins at the phase-4 gate, once its horizon and threshold are set (ADR 0003 C1).
"""

from hft.features.report import FEATURE_REPORT
from hft.features.stage import FEATURES
from hft.labels.report import LABEL_REPORT
from hft.runner import Stage

STAGES: tuple[Stage, ...] = (FEATURES, FEATURE_REPORT, LABEL_REPORT)
