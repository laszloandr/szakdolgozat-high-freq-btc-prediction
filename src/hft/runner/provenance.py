"""Code version and environment of a run (requirement T1)."""

import hashlib
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

# src/hft/runner/provenance.py -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def git_state(root: Path) -> tuple[str | None, bool | None]:
    """(commit sha, uncommitted changes?), or (None, None) when git or the checkout is missing."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout
    except OSError, subprocess.CalledProcessError:
        return None, None
    return sha, bool(status.strip())


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment(device: torch.device | None) -> dict[str, str | None]:
    lock = PROJECT_ROOT / "uv.lock"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": _package_version("numpy"),
        "pydantic": _package_version("pydantic"),
        "pyarrow": _package_version("pyarrow"),
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "device": str(device) if device is not None else None,
    }
