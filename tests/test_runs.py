import json

import pytest
from helpers import ONE, make_cfg

from hft.runner import execute
from hft.runs import diff_runs, list_runs, show_run

pytestmark = pytest.mark.usefixtures("clean_git")


def test_list_show_and_diff_two_runs(tmp_path):
    a = execute(make_cfg(tmp_path, a=1), [ONE])
    b = execute(make_cfg(tmp_path, a=2), [ONE])
    (a.run_dir / "metrics.json").write_text(json.dumps({"val": {"macro_f1": 0.40}}))
    (b.run_dir / "metrics.json").write_text(json.dumps({"val": {"macro_f1": 0.45}}))

    runs = list_runs(tmp_path)
    assert [r["run_id"] for r in runs] == sorted([a.run_id, b.run_id])
    assert all(r["status"] == "succeeded" for r in runs)
    assert runs[0]["metrics"] in ({"val.macro_f1": 0.40}, {"val.macro_f1": 0.45})

    assert show_run(tmp_path, a.run_id)["run_id"] == a.run_id
    assert show_run(tmp_path, "latest")["run_id"] == b.run_id

    diff = diff_runs(tmp_path, a.run_id, b.run_id)
    assert diff["config"] == {"a.value": (1, 2)}
    assert diff["metrics"] == {"val.macro_f1": (0.40, 0.45)}
    assert diff["code"] == {}


def test_list_on_empty_root_is_empty(tmp_path):
    assert list_runs(tmp_path) == []


def test_unknown_run_raises(tmp_path):
    with pytest.raises(LookupError, match="nope"):
        show_run(tmp_path, "nope")
