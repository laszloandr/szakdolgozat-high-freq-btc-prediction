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


# Modules allowed to open the test split; phase 7 adds the `hft eval --final` path (D4).
TEST_SPLIT_READERS: set[str] = set()


GUARDED_CALLS = {"days", "WindowDataset"}  # the functions that take `allow_test`


def allow_test_violations(source: str) -> list[int]:
    """Lines where code could open the test split (D4).

    Allowed: passing the constant False, or forwarding `allow_test=allow_test` from inside a
    function whose own `allow_test` parameter defaults to False (or has no default) and is never
    reassigned. Everything else is a violation: another value, a parameter defaulting to anything
    but False, an assignment to `allow_test`, and `**` keyword arguments to a guarded call.
    """
    hits: list[int] = []

    def visit(node: ast.AST, has_param: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            positional = args.posonlyargs + args.args
            with_default = positional[len(positional) - len(args.defaults) :]
            pairs = list(zip(with_default, args.defaults, strict=True))
            pairs += [
                (a, d)
                for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)
                if d is not None
            ]
            names = {a.arg for a in positional + args.kwonlyargs}
            for arg, default in pairs:
                if arg.arg == "allow_test" and not (
                    isinstance(default, ast.Constant) and default.value is False
                ):
                    hits.append(node.lineno)
            has_param = "allow_test" in names
        if (
            isinstance(node, ast.Name)
            and node.id == "allow_test"
            and isinstance(node.ctx, ast.Store)
        ):
            hits.append(node.lineno)
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            for kw in node.keywords:
                if kw.arg is None and name in GUARDED_CALLS:
                    hits.append(node.lineno)
                if kw.arg != "allow_test":
                    continue
                false = isinstance(kw.value, ast.Constant) and kw.value.value is False
                forwarded = (
                    has_param and isinstance(kw.value, ast.Name) and kw.value.id == "allow_test"
                )
                if not (false or forwarded):
                    hits.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, has_param)

    visit(ast.parse(source), False)
    return sorted(set(hits))


def test_only_the_final_evaluation_passes_allow_test():
    """D4: no module outside the final evaluation can open the test split."""
    hits = []
    for path in SOURCES:
        module = ".".join(path.relative_to(SRC).with_suffix("").parts)
        if module in TEST_SPLIT_READERS:
            continue
        hits += [f"{path.relative_to(REPO)}:{n}" for n in allow_test_violations(path.read_text())]
    assert not hits, hits


@pytest.mark.parametrize(
    "source",
    [
        "days(cfg, Split.TEST, allow_test=True)",
        "ds(x, allow_test=flag)",
        "ds(x, allow_test=allow_test)",  # forwarding without a parameter of that name
        "def run(cfg, allow_test=True):\n    ds(cfg, allow_test=allow_test)",
        "def run(cfg, *, allow_test=None):\n    ds(cfg, allow_test=allow_test)",
        "allow_test = True\ndays(cfg.splits, Split.TEST, allow_test=allow_test)",
        "def run(cfg, allow_test=False):\n    allow_test = True\n"
        "    ds(cfg, allow_test=allow_test)",
        'days(cfg, Split.TEST, **{"allow_test": True})',
        "WindowDataset(cfg, Split.TEST, **opts)",
    ],
)
def test_the_allow_test_guard_detects_a_way_to_open_the_test_split(source):
    assert allow_test_violations(source)


@pytest.mark.parametrize(
    "source",
    [
        "ok(x, allow_test=False)",
        "def f(cfg, *, allow_test=False):\n    days(cfg, Split.VAL, allow_test=allow_test)",
        "def f(cfg, allow_test):\n    days(cfg, Split.VAL, allow_test=allow_test)",
        '"""Only `hft eval --final` passes `allow_test=True`."""',  # a docstring is not code
    ],
)
def test_the_allow_test_guard_accepts_safe_code(source):
    assert allow_test_violations(source) == []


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
