"""The pipeline: a fixed, ordered list of stages (no DAG; local-pipeline-requirements.md §6).

Stages are added by the phases that implement them (docs/project/implementation-plan.md §3):
features → labels → train → eval → backtest → report.
"""

from hft.features.report import FEATURE_REPORT
from hft.features.stage import FEATURES
from hft.runner import Stage

STAGES: tuple[Stage, ...] = (FEATURES, FEATURE_REPORT)
