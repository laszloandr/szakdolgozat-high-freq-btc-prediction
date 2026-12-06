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
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator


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


class Config(Section):
    run: RunConfig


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
