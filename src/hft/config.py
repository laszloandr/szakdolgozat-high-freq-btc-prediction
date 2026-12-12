"""Configuration: load a YAML file, expand environment variables, validate, hash.

Every value that differs between runs lives in a config file, never in code
(.claude/rules/config.md). The whole file is validated before any stage starts (requirement R7):
unknown keys, wrong types and missing values are errors. Later phases add their own sections to
`Config`.
"""

import hashlib
import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ConfigError(Exception):
    """The configuration file cannot be read or is invalid."""


class Section(BaseModel):
    """Base for every config section: immutable, unknown keys rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RunConfig(Section):
    """How and where a run executes. Not part of any stage's cache key."""

    name: str
    seed: int
    data_root: Path
    device: Literal["auto", "cpu", "mps"]
    provisional: bool = False

    @field_validator("data_root")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return value.expanduser().absolute()


Severity = Literal["warn", "fail"]


class DownloadConfig(Section):
    base_url: str
    workers: int = Field(ge=1)
    max_raw_days: int = Field(ge=1)
    retries: int = Field(ge=0)
    backoff_s: float = Field(gt=0)
    timeout_s: float = Field(gt=0)


class ChecksConfig(Section):
    """Severity of each per-day integrity check (docs/project/data-download.md)."""

    crossed_book: Severity
    thin_side: Severity
    nonpositive: Severity
    gap: Severity
    delete_missing: Severity
    snapshot_mismatch: Severity


class IngestConfig(Section):
    """`hft ingest`: which order book days to fetch, how to rebuild them and where to keep them."""

    source: Literal["bybit"]
    market: Literal["spot"]
    symbol: str
    source_depth: int = Field(ge=1)
    start: date
    end: date
    raw_dir: Path
    levels: int = Field(ge=1)
    clock: Literal["ts", "cts"]
    gap_max_s: float = Field(gt=0)
    min_free_disk_gb: float = Field(ge=0)
    delete_raw: bool
    download: DownloadConfig
    checks: ChecksConfig

    @field_validator("raw_dir")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return value.expanduser().absolute()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.end < self.start:
            raise ValueError(f"end {self.end} is before start {self.start}")
        if self.levels > self.source_depth:
            raise ValueError(f"levels {self.levels} exceed source_depth {self.source_depth}")
        return self


class FeaturesConfig(Section):
    """The `features` stage: the 200 ms grid cache and per-day statistics (ADR 0002)."""

    book: str  # store directory under <data_root>/lob/
    start: date
    end: date
    grid_ms: int = Field(gt=0)
    depth: int = Field(ge=1)
    gap_max_s: float = Field(gt=0)
    norm_days: int = Field(ge=1)
    tick: float = Field(gt=0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.end < self.start:
            raise ValueError(f"end {self.end} is before start {self.start}")
        scale = round(1 / self.tick)
        if scale < 1 or abs(1 / self.tick - scale) > 1e-9:
            raise ValueError(f"tick {self.tick} must be 1 / integer")
        if abs(self.gap_max_s * 1000 - round(self.gap_max_s * 1000)) > 1e-9:
            raise ValueError(f"gap_max_s {self.gap_max_s} must be whole milliseconds")
        return self

    @property
    def gap_max_ms(self) -> int:
        return round(self.gap_max_s * 1000)


class FeatureReportConfig(Section):
    """The `feature_report` stage; a section of its own, so a change never rebuilds the cache."""

    regime_switch: date  # first day of Bybit's 100 ms publication regime (ADR 0001)


def _distinct_non_negative(name: str, values: tuple[float, ...]) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} is empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} has duplicates: {list(values)}")
    if any(v < 0 for v in values):
        raise ValueError(f"{name} has a negative value: {list(values)}")
    return values


class LabelEvidenceConfig(Section):
    """The `label_report` stage: candidates for the phase-4 gate (ADR 0003 A1, A2, C3, C5).

    Horizons are durations in seconds; thresholds and cost levels are in bps of the mid.
    """

    horizons_s: tuple[float, ...]
    thresholds_bps: tuple[float, ...]
    cost_levels_bps: tuple[float, ...]

    @model_validator(mode="after")
    def _lists(self) -> Self:
        _distinct_non_negative("horizons_s", self.horizons_s)
        _distinct_non_negative("thresholds_bps", self.thresholds_bps)
        _distinct_non_negative("cost_levels_bps", self.cost_levels_bps)
        if any(c == 0 for c in self.cost_levels_bps):
            raise ValueError("cost_levels_bps must be positive")
        return self


class LabelsConfig(Section):
    """The `labels` stage: one horizon and one threshold, set at the phase-4 gate (ADR 0003 D)."""

    horizon_s: float
    threshold_bps: float = Field(ge=0)


DateRange = tuple[date, date]


class SplitsConfig(Section):
    """Chronological date ranges (inclusive) and the embargo between them (ADR 0002 A12)."""

    embargo_days: int = Field(ge=0)
    warmup: DateRange
    train: DateRange
    val: DateRange
    test: DateRange

    @model_validator(mode="after")
    def _chronological(self) -> Self:
        ranges = [
            ("warmup", self.warmup),
            ("train", self.train),
            ("val", self.val),
            ("test", self.test),
        ]
        for name, (a, b) in ranges:
            if b < a:
                raise ValueError(f"{name}: end {b} is before start {a}")
        if (self.train[0] - self.warmup[1]).days != 1:
            raise ValueError("train must start the day after warm-up ends")
        for (n1, r1), (n2, r2) in zip(ranges[1:], ranges[2:], strict=False):
            gap = (r2[0] - r1[1]).days - 1
            if gap < self.embargo_days:
                raise ValueError(
                    f"{n2} starts {gap} day(s) after {n1} ends; the embargo is "
                    f"{self.embargo_days} day(s)"
                )
        return self


class Config(Section):
    run: RunConfig
    ingest: IngestConfig | None = None
    features: FeaturesConfig | None = None
    splits: SplitsConfig | None = None
    feature_report: FeatureReportConfig | None = None
    label_evidence: LabelEvidenceConfig | None = None
    labels: LabelsConfig | None = None

    @model_validator(mode="after")
    def _cross_sections(self) -> Self:
        f, s = self.features, self.splits
        horizons = list(self.label_evidence.horizons_s) if self.label_evidence else []
        horizons += [self.labels.horizon_s] if self.labels else []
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
        return self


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
