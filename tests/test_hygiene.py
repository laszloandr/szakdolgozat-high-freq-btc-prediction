"""Repository-wide guards for defects D8, D9, D11 and D17 (docs/project/known-defects.md)."""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
SOURCES = sorted(SRC.rglob("*.py"))

FORBIDDEN = {
    r"\bcuda\b": "CUDA-only code (D8)",
    r"\bcudf\b": "cuDF (D8)",
    r"\bcupy\b": "CuPy (D8)",
    r"\bpandas\b": "pandas; use polars (D8)",
    r"float16": "float16 storage (D15)",
    r"autocast": "AMP autocast (D8)",
    r"GradScaler": "AMP GradScaler (D8)",
    r"\binput\(": "interactive prompt in pipeline code",
    r"filterwarnings\(\s*['\"]ignore": "global warning filter (D17)",
    r"szakdolgozat-high-freq-btc-prediction": "repo directory name in a path (D9)",
    r"data_raw|data_normalized": "hard-coded data directory (D9)",
}


def test_sources_exist():
    assert SOURCES, "no Python sources found under src/"


@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_no_forbidden_pattern_in_src(pattern):
    hits = [
        f"{path.relative_to(REPO)}:{n}"
        for path in SOURCES
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if re.search(pattern, line)
    ]
    assert not hits, f"{FORBIDDEN[pattern]}: {hits}"


def test_no_swallowed_exceptions_in_src():
    """No bare `except:` and no handler whose whole body is `pass` (D17)."""
    hits = []
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ExceptHandler) and (
                node.type is None or all(isinstance(s, ast.Pass) for s in node.body)
            ):
                hits.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert not hits, hits


def test_importing_every_module_prints_nothing():
    code = (
        "import importlib, pkgutil, hft\n"
        "for m in pkgutil.walk_packages(hft.__path__, 'hft.'):\n"
        "    importlib.import_module(m.name)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""


def tracked(pattern: str = "") -> list[Path]:
    args = ["git", "ls-files", "-z"] + ([pattern] if pattern else [])
    result = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        pytest.skip("not a git checkout")
    return [REPO / p for p in result.stdout.split("\0") if p]


def test_no_tracked_file_over_1_mb():
    big = [
        str(p.relative_to(REPO)) for p in tracked() if p.is_file() and p.stat().st_size > 1 << 20
    ]
    assert not big, f"large tracked files (D11): {big}"


def test_tracked_notebooks_have_no_outputs():
    with_output = [
        str(p.relative_to(REPO))
        for p in tracked("*.ipynb")
        if p.is_file() and any(c.get("outputs") for c in json.loads(p.read_text()).get("cells", []))
    ]
    assert not with_output, f"notebooks committed with outputs: {with_output}"
