"""Cache keys: a stage's stored output may be reused only if config, inputs and code all match.

The code component is computed from the source files on disk, so a change to a stage's logic
invalidates its cache without anyone bumping a version (.claude/skills/pipeline/SKILL.md).
"""

import hashlib
import importlib.util
from pathlib import Path

from hft.config import Config, config_hash, to_plain
from hft.runner.stage import Stage


class RunnerError(Exception):
    """The pipeline definition or the requested selection is invalid."""


def _source_files(module_name: str) -> list[tuple[str, Path]]:
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.origin is None:
        raise RunnerError(f"cannot locate the source of module {module_name!r}")
    if spec.submodule_search_locations:
        files = []
        for location in spec.submodule_search_locations:
            root = Path(location)
            files += [(str(p.relative_to(root)), p) for p in root.rglob("*.py")]
        return sorted(files)
    origin = Path(spec.origin)
    return [(origin.name, origin)]


def code_modules(stage: Stage, cfg: Config) -> list[str]:
    """The modules whose source is part of the stage's key: its declared code (default: the module
    of `fn`) and the module that defines each config section it declares (ADR 0005 A1)."""
    modules = set(stage.code or (stage.fn.__module__,))
    for section in stage.config_sections:
        value = getattr(cfg, section, None)
        if value is None:
            raise RunnerError(
                f"stage {stage.name!r} needs config section {section!r}, which is not set"
            )
        modules.add(type(value).__module__)
    return sorted(modules)


def code_hash(stage: Stage, cfg: Config) -> str:
    digest = hashlib.sha256()
    for module_name in code_modules(stage, cfg):
        digest.update(module_name.encode())
        for relative, path in _source_files(module_name):
            digest.update(relative.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def data_identity(stage: Stage, cfg: Config) -> object:
    """The stage's declared input-data identity; RunnerError if it cannot be determined."""
    if stage.data_key is None:
        return None
    try:
        return stage.data_key(cfg)
    except Exception as exc:
        raise RunnerError(f"stage {stage.name!r}: cannot identify its input data: {exc}") from exc


def stage_key(stage: Stage, cfg: Config, upstream_keys: dict[str, str]) -> str:
    code = code_hash(stage, cfg)  # first: it refuses a declared section that is not set
    return config_hash(
        {
            "stage": stage.name,
            "config": {s: to_plain(getattr(cfg, s)) for s in stage.config_sections},
            "seed": cfg.run.seed if stage.seeded else None,
            "inputs": {name: upstream_keys[name] for name in stage.inputs},
            "data": data_identity(stage, cfg),
            "code": code,
        }
    )


def stage_output(data_root: Path, stage_name: str, key: str) -> Path:
    return data_root / "cache" / stage_name / key
