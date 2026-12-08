import json
from pathlib import Path

import pytest
from book_factory import write_smoke_days
from helpers import BAD

from hft import pipeline
from hft.cli import main
from hft.runner import Stage

REPO = Path(__file__).resolve().parents[1]
SMOKE = str(REPO / "configs" / "smoke.yaml")

pytestmark = pytest.mark.usefixtures("clean_git")


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    """Working directory with the synthetic order book days the smoke config reads."""
    monkeypatch.chdir(tmp_path)
    write_smoke_days(tmp_path / ".smoke")
    return tmp_path


def test_smoke_config_runs(in_tmp, capsys):
    assert main(["run", "--config", SMOKE]) == 0
    latest = in_tmp / ".smoke" / "runs" / "latest"
    m = json.loads((latest / "manifest.json").read_text())
    assert m["status"] == "succeeded"
    assert m["provisional"]["flag"] is True
    assert m["run_id"] in capsys.readouterr().out


def test_invalid_config_exits_2_without_a_run(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        f"run:\n  name: x\n  seed: 0\n  data_root: {tmp_path}\n  device: cpu\n  oops: 1\n"
    )
    assert main(["run", "--config", str(bad)]) == 2
    assert not (tmp_path / "runs").exists()
    assert "oops" in capsys.readouterr().err


def test_unknown_stage_exits_2(in_tmp, capsys):
    assert main(["run", "--config", SMOKE, "--from", "nope"]) == 2
    assert "nope" in capsys.readouterr().err


def test_failed_stage_exits_1(in_tmp, monkeypatch):
    first = Stage("one", lambda ctx: None)
    monkeypatch.setattr(pipeline, "STAGES", (first, BAD))
    assert main(["run", "--config", SMOKE]) == 1


def test_runs_commands(in_tmp, capsys):
    main(["run", "--config", SMOKE])
    main(["run", "--config", SMOKE])
    capsys.readouterr()

    assert main(["runs", "list", "--config", SMOKE]) == 0
    listing = capsys.readouterr().out
    run_ids = sorted(p.name for p in (in_tmp / ".smoke" / "runs").iterdir() if not p.is_symlink())
    assert all(r in listing for r in run_ids)

    assert main(["runs", "show", run_ids[0], "--config", SMOKE]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == run_ids[0]

    assert main(["runs", "diff", run_ids[0], run_ids[1], "--config", SMOKE]) == 0
    assert "no differences" in capsys.readouterr().out

    assert main(["runs", "show", "nope", "--config", SMOKE]) == 2
