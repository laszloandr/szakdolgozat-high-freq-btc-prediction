"""Configuration: load a YAML file, expand environment variables, validate, hash.

Every value that differs between runs lives in a config file, never in code
(.claude/rules/config.md). The whole file is validated before any stage starts (requirement R7):
unknown keys, wrong types and missing values are errors. Each section's model lives in its own
module under `hft.sections` (ADR 0005 A1); this module aggregates them, adds the checks across
sections and loads the file. No stage hashes this module, so adding a section here never changes
an existing stage's cache key.
"""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ValidationError, model_validator

from hft.sections.base import Section
from hft.sections.bench_chunks import BenchChunksConfig
from hft.sections.bench_data import BenchDataConfig, BenchInput
from hft.sections.bench_threads import BenchThreadsConfig
from hft.sections.dataset import DatasetConfig
from hft.sections.evaluation import EvaluationConfig
from hft.sections.feature_report import FeatureReportConfig
from hft.sections.features import FeaturesConfig
from hft.sections.ingest import ChecksConfig, DownloadConfig, IngestConfig, Severity
from hft.sections.label_evidence import LabelEvidenceConfig
from hft.sections.labels import LabelsConfig
from hft.sections.pilot import PilotConfig
from hft.sections.pilot_horizon import PilotHorizonConfig
from hft.sections.run import RunConfig
from hft.sections.splits import DateRange, SplitsConfig

__all__ = [
    "BenchChunksConfig",
    "BenchDataConfig",
    "BenchInput",
    "BenchThreadsConfig",
    "ChecksConfig",
    "Config",
    "ConfigError",
    "DatasetConfig",
    "DateRange",
    "DownloadConfig",
    "EvaluationConfig",
    "FeatureReportConfig",
    "FeaturesConfig",
    "IngestConfig",
    "LabelEvidenceConfig",
    "LabelsConfig",
    "PilotConfig",
    "PilotHorizonConfig",
    "RunConfig",
    "Section",
    "Severity",
    "SplitsConfig",
    "config_hash",
    "dump_config",
    "load_config",
    "to_plain",
]


class ConfigError(Exception):
    """The configuration file cannot be read or is invalid."""


class Config(Section):
    run: RunConfig
    ingest: IngestConfig | None = None
    features: FeaturesConfig | None = None
    splits: SplitsConfig | None = None
    feature_report: FeatureReportConfig | None = None
    label_evidence: LabelEvidenceConfig | None = None
    labels: LabelsConfig | None = None
    dataset: DatasetConfig | None = None
    bench_data: BenchDataConfig | None = None
    bench_chunks: BenchChunksConfig | None = None
    bench_threads: BenchThreadsConfig | None = None
    evaluation: EvaluationConfig | None = None
    pilot: PilotConfig | None = None
    pilot_horizon: PilotHorizonConfig | None = None

    @model_validator(mode="after")
    def _cross_sections(self) -> Self:
        f, s = self.features, self.splits
        horizons = list(self.label_evidence.horizons_s) if self.label_evidence else []
        horizons += [self.labels.horizon_s] if self.labels else []
        ph = self.pilot_horizon
        horizons += [h.horizon_s for h in ph.horizons] if ph else []
        if horizons:
            if f is None:
                raise ValueError("label horizons need the features section (grid_ms)")
            for h in horizons:
                ms = h * 1000
                if h <= 0 or h >= 86_400 or abs(ms - round(ms)) > 1e-6 or round(ms) % f.grid_ms:
                    raise ValueError(
                        f"horizon {h} s must be a positive multiple of grid_ms ({f.grid_ms} ms) "
                        "shorter than one day"
                    )
        if f is not None and s is not None:
            warmup_days = (s.warmup[1] - s.warmup[0]).days + 1
            if warmup_days != f.norm_days:
                raise ValueError(
                    f"warm-up has {warmup_days} day(s); it must equal features.norm_days "
                    f"({f.norm_days})"
                )
            if s.warmup[0] < f.start or s.test[1] > f.end:
                raise ValueError("the splits must lie inside features.start … features.end")
        self._check_dataset()
        self._check_pilot()
        self._check_pilot_horizon()
        return self

    def _check_dataset(self) -> None:
        """The dataset reads the feature and label caches of these sections, and its windows,
        horizons and strides must fit inside the embargo (D4; evaluation-protocol.md)."""
        for bench in ("bench_data", "bench_chunks", "bench_threads"):
            if getattr(self, bench) is not None and self.dataset is None:
                raise ValueError(f"{bench} needs the dataset section")
        d = self.dataset
        if d is None:
            return
        for name in ("features", "splits", "labels"):
            if getattr(self, name) is None:
                raise ValueError(f"the dataset section needs the {name} section")
        grid_ms = self.features.grid_ms
        span_ms = (d.history + d.train_stride) * grid_ms + round(self.labels.horizon_s * 1000)
        embargo_ms = self.splits.embargo_days * 86_400_000
        if embargo_ms < span_ms:
            raise ValueError(
                f"the embargo ({self.splits.embargo_days} day(s)) is shorter than window + horizon "
                f"+ stride ({span_ms / 1000:g} s)"
            )
        b = self.bench_chunks
        if b is not None:
            train_days = (self.splits.train[1] - self.splits.train[0]).days + 1
            if max(b.chunk_days) * b.chunks > train_days:
                raise ValueError(
                    f"bench_chunks needs {max(b.chunk_days)} x {b.chunks} distinct train days; "
                    f"the train split has {train_days}"
                )
        t = self.bench_threads
        if t is not None:
            train_days = (self.splits.train[1] - self.splits.train[0]).days + 1
            per_epoch = -(-train_days // d.train_chunk_days)
            if t.chunks > per_epoch:
                raise ValueError(
                    f"bench_threads reads {t.chunks} chunks of an epoch; {train_days} train days "
                    f"in chunks of at most {d.train_chunk_days} days give {per_epoch}"
                )

    def _check_pilot(self) -> None:
        """The pilot's windows fit its common history, its samples the embargo, and the cluster
        scales the spacing of its val points."""
        p = self.pilot
        if p is None:
            return
        if self.dataset is None or self.evaluation is None:
            raise ValueError("the pilot needs the dataset and evaluation sections")
        for name, v in p.variants.items():
            span = (v.window - 1) * v.row_step + 1
            if span > p.history_rows:
                raise ValueError(
                    f"pilot variant {name} spans {span} rows, more than history_rows "
                    f"({p.history_rows})"
                )
        grid_ms = self.features.grid_ms
        need_ms = (p.history_rows + p.train_stride) * grid_ms + round(self.labels.horizon_s * 1000)
        if self.splits.embargo_days * 86_400_000 < need_ms:
            raise ValueError("the embargo is shorter than the pilot's history, stride and horizon")
        spacing_ms = p.final_val_stride * grid_ms
        for s in self.evaluation.clusters.scales_s:
            if s * 1000 % spacing_ms:
                raise ValueError(
                    f"the cluster scale {s} s is no multiple of the spacing of the pilot's last "
                    f"val points ({spacing_ms / 1000:g} s)"
                )

    def _check_pilot_horizon(self) -> None:
        """The longest horizon fits the embargo, the trailing times the grid and the history."""
        ph, p = self.pilot_horizon, self.pilot
        if ph is None:
            return
        if p is None:
            raise ValueError("pilot_horizon needs the pilot section: it trains with its settings")
        grid_ms = self.features.grid_ms
        longest = round(max(h.horizon_s for h in ph.horizons) * 1000)
        if self.splits.embargo_days * 86_400_000 < (
            (p.history_rows + p.train_stride) * grid_ms + longest
        ):
            raise ValueError("the embargo is shorter than pilot_horizon's history and horizon")
        v = p.variants[ph.variant]
        span_ms = ((v.window - 1) * v.row_step + 1) * grid_ms
        for s in (ph.flow_s, *ph.logistic_s):
            ms = s * 1000
            if abs(ms - round(ms)) > 1e-6 or round(ms) % grid_ms or round(ms) > span_ms:
                raise ValueError(
                    f"pilot_horizon averages over {s} s: not a multiple of grid_ms ({grid_ms} ms) "
                    f"within variant {ph.variant}'s window ({span_ms / 1000:g} s)"
                )


_ENV_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise ConfigError(f"environment variable {name} is not set")
        return os.environ[name]

    return _ENV_VAR.sub(replace, text)


def load_config[C: Config](path: str | Path, model: type[C] = Config) -> C:
    """Read, expand `${VAR}` references and validate a config file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    try:
        data = yaml.safe_load(_expand_env(text))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping of sections")
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{path}: invalid configuration\n{exc}") from exc


def to_plain(model: BaseModel) -> dict[str, Any]:
    """JSON-compatible dict of a config or section."""
    return model.model_dump(mode="json")


def dump_config(cfg: Config) -> str:
    """The effective configuration as YAML, as stored with each run."""
    return yaml.safe_dump(to_plain(cfg), sort_keys=True)


def config_hash(data: Any) -> str:
    """SHA-256 of a JSON-compatible value, independent of key order."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
