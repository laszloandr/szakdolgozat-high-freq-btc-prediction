"""List, show and compare runs from their run records (requirement R5)."""

import json
from pathlib import Path
from typing import Any

import yaml


def _run_dir(data_root: Path, run_id: str) -> Path:
    path = Path(data_root) / "runs" / run_id
    if not (path / "manifest.json").is_file():
        raise LookupError(f"no run {run_id!r} under {Path(data_root) / 'runs'}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.is_file() else {}


def _flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(data, dict):
        return {prefix: data}
    flat: dict[str, Any] = {}
    for key, value in data.items():
        flat.update(_flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def _diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    fa, fb = _flatten(a), _flatten(b)
    return {
        k: (fa.get(k), fb.get(k)) for k in sorted(fa.keys() | fb.keys()) if fa.get(k) != fb.get(k)
    }


def list_runs(data_root: Path) -> list[dict[str, Any]]:
    """One summary per run, oldest first."""
    root = Path(data_root) / "runs"
    if not root.is_dir():
        return []
    summaries = []
    for path in sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink()):
        record = _read_json(path / "manifest.json")
        if not record:
            continue
        summaries.append(
            {
                "run_id": record["run_id"],
                "status": record["status"],
                "started_at": record["started_at"],
                "duration_s": record["duration_s"],
                "provisional": record["provisional"]["flag"],
                "metrics": _flatten(_read_json(path / "metrics.json")),
            }
        )
    return summaries


def show_run(data_root: Path, run_id: str) -> dict[str, Any]:
    """The full run record. `run_id` may be "latest"."""
    return _read_json(_run_dir(data_root, run_id) / "manifest.json")


def diff_runs(data_root: Path, a: str, b: str) -> dict[str, dict[str, tuple[Any, Any]]]:
    """Differences in configuration, metrics, code version and environment."""
    dir_a, dir_b = _run_dir(data_root, a), _run_dir(data_root, b)
    rec_a, rec_b = show_run(data_root, a), show_run(data_root, b)
    return {
        "config": _diff(
            yaml.safe_load((dir_a / "config.yaml").read_text()),
            yaml.safe_load((dir_b / "config.yaml").read_text()),
        ),
        "metrics": _diff(_read_json(dir_a / "metrics.json"), _read_json(dir_b / "metrics.json")),
        "code": _diff(rec_a["code"], rec_b["code"]),
        "environment": _diff(rec_a["environment"], rec_b["environment"]),
    }


def format_list(runs: list[dict[str, Any]]) -> str:
    if not runs:
        return "no runs"
    lines = []
    for r in runs:
        flag = " provisional" if r["provisional"] else ""
        metrics = " ".join(f"{k}={v}" for k, v in r["metrics"].items())
        lines.append(
            f"{r['run_id']}  {r['status']:<11} {r['duration_s']}s{flag}  {metrics}".rstrip()
        )
    return "\n".join(lines)


def format_diff(diff: dict[str, dict[str, tuple[Any, Any]]]) -> str:
    lines = []
    for section, changes in diff.items():
        for key, (old, new) in changes.items():
            lines.append(f"{section}.{key}: {old!r} -> {new!r}")
    return "\n".join(lines) or "no differences"
