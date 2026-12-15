import json
import sys
import textwrap
from pathlib import Path

import pytest
from helpers import BAD, CALLS, ONE, SEEDED, THREE, TWO, UNSEEDED, make_cfg

from hft.runner import RunnerError, Stage, execute, provenance

pytestmark = pytest.mark.usefixtures("clean_git")


def manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text())


def statuses(run_dir: Path) -> list[str]:
    return [s["status"] for s in manifest(run_dir)["stages"]]


def test_successful_run_writes_complete_record(tmp_path):
    res = execute(make_cfg(tmp_path), [ONE, TWO])

    assert res.status == "succeeded"
    m = manifest(res.run_dir)
    assert m["run_id"] == res.run_id
    assert m["status"] == "succeeded"
    assert m["code"] == {"git_sha": "abc123", "dirty": False}
    assert m["seed"] == 0
    for field in ("started_at", "ended_at", "duration_s", "config_hash", "environment", "inputs"):
        assert field in m
    assert {"python", "torch", "platform", "device"} <= set(m["environment"])
    assert statuses(res.run_dir) == ["succeeded", "succeeded"]
    assert (Path(m["stages"][1]["output"]) / "y.txt").read_text() == "11"
    assert (res.run_dir / "config.yaml").is_file()
    log = (res.run_dir / "run.log").read_text()
    assert "one" in log and "two" in log
    assert (tmp_path / "runs" / "latest").resolve() == res.run_dir.resolve()


def test_identical_rerun_reuses_every_stage(tmp_path):
    first = execute(make_cfg(tmp_path), [ONE, TWO])
    second = execute(make_cfg(tmp_path), [ONE, TWO])

    assert CALLS == ["one", "two"]
    assert statuses(second.run_dir) == ["reused", "reused"]
    keys = [[s["key"] for s in manifest(r.run_dir)["stages"]] for r in (first, second)]
    assert keys[0] == keys[1]


def test_force_recomputes(tmp_path):
    execute(make_cfg(tmp_path), [ONE, TWO])
    res = execute(make_cfg(tmp_path), [ONE, TWO], force=True)

    assert CALLS == ["one", "two", "one", "two"]
    assert statuses(res.run_dir) == ["succeeded", "succeeded"]
    assert (Path(manifest(res.run_dir)["stages"][1]["output"]) / "y.txt").read_text() == "11"


def test_declared_section_change_invalidates_stage_and_downstream(tmp_path):
    execute(make_cfg(tmp_path, a=1), [ONE, TWO])
    res = execute(make_cfg(tmp_path, a=2), [ONE, TWO])

    assert statuses(res.run_dir) == ["succeeded", "succeeded"]
    assert (Path(manifest(res.run_dir)["stages"][1]["output"]) / "y.txt").read_text() == "22"


def test_section_change_only_invalidates_stages_that_declare_it(tmp_path):
    execute(make_cfg(tmp_path, b=1), [ONE, TWO])
    res = execute(make_cfg(tmp_path, b=2), [ONE, TWO])

    assert statuses(res.run_dir) == ["reused", "succeeded"]


def test_run_section_is_not_part_of_the_cache_key(tmp_path):
    execute(make_cfg(tmp_path, name="first"), [ONE, TWO])
    res = execute(make_cfg(tmp_path, name="second", provisional=True), [ONE, TWO])

    assert statuses(res.run_dir) == ["reused", "reused"]


def test_stage_sees_only_its_declared_sections(tmp_path):
    seen = {}

    def look(ctx):
        seen["sections"] = set(ctx.config)
        seen["device"] = ctx.device.type

    execute(make_cfg(tmp_path), [Stage("look", look, config_sections=("b",))])
    assert seen == {"sections": {"b"}, "device": "cpu"}


def test_code_change_invalidates_stage(tmp_path, monkeypatch):
    mod_dir = tmp_path / "mods"
    mod_dir.mkdir()
    source = mod_dir / "dyn_stage.py"
    source.write_text(
        textwrap.dedent(
            """
            def run(ctx):
                (ctx.output_dir / "o.txt").write_text("v1")
            """
        )
    )
    monkeypatch.syspath_prepend(str(mod_dir))
    import dyn_stage

    try:
        stage = Stage("dyn", dyn_stage.run)
        first = execute(make_cfg(tmp_path / "root"), [stage])
        source.write_text(source.read_text() + "\n# changed\n")
        second = execute(make_cfg(tmp_path / "root"), [stage])
    finally:
        sys.modules.pop("dyn_stage", None)

    assert statuses(second.run_dir) == ["succeeded"]
    assert (
        manifest(first.run_dir)["stages"][0]["key"] != manifest(second.run_dir)["stages"][0]["key"]
    )


def test_section_model_source_is_part_of_the_key_of_the_stages_that_declare_it(
    tmp_path, monkeypatch
):
    # ADR 0005 A1: a stage's key covers the module that defines each of its config sections, so
    # editing one section's model invalidates only the stages that declare that section
    from hft.config import Config
    from hft.runner.cache import code_modules, stage_key

    mod_dir = tmp_path / "mods"
    mod_dir.mkdir()
    for name in ("dyn_sec_p", "dyn_sec_q"):
        (mod_dir / f"{name}.py").write_text(
            "from hft.sections.base import Section\n\n\nclass S(Section):\n    value: int\n"
        )
    monkeypatch.syspath_prepend(str(mod_dir))
    import dyn_sec_p
    import dyn_sec_q

    try:

        class Cfg(Config):
            p: dyn_sec_p.S
            q: dyn_sec_q.S

        from hft.config import RunConfig

        cfg = Cfg(
            run=RunConfig(name="t", seed=0, data_root=tmp_path, device="cpu"),
            p=dyn_sec_p.S(value=1),
            q=dyn_sec_q.S(value=1),
        )
        sp = Stage("sp", lambda ctx: None, config_sections=("p",))
        sq = Stage("sq", lambda ctx: None, config_sections=("q",))
        assert "dyn_sec_p" in code_modules(sp, cfg) and "dyn_sec_q" not in code_modules(sp, cfg)
        before = stage_key(sp, cfg, {}), stage_key(sq, cfg, {})
        path = mod_dir / "dyn_sec_p.py"
        path.write_text(path.read_text() + "\n# changed\n")
        after = stage_key(sp, cfg, {}), stage_key(sq, cfg, {})
    finally:
        sys.modules.pop("dyn_sec_p", None)
        sys.modules.pop("dyn_sec_q", None)

    assert before[0] != after[0]
    assert before[1] == after[1]


def test_no_pipeline_stage_hashes_the_config_aggregator():
    # ADR 0005 A1: adding a section for a later phase to hft/config.py must not change the keys
    # (and so rebuild the caches) of the existing stages
    from hft import pipeline
    from hft.runner.cache import code_modules

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "bybit-spot-btcusdt.yaml"
    from hft.config import load_config

    cfg = load_config(cfg_path)
    for stage in pipeline.STAGES:
        modules = code_modules(stage, cfg)
        assert "hft.config" not in modules, stage.name
        for section in stage.config_sections:
            assert f"hft.sections.{section}" in modules, (stage.name, section)


def test_seed_is_part_of_the_key_only_for_seeded_stages(tmp_path):
    execute(make_cfg(tmp_path, seed=0), [SEEDED])
    res = execute(make_cfg(tmp_path, seed=1), [SEEDED])
    assert statuses(res.run_dir) == ["succeeded"]

    other = tmp_path / "other"
    execute(make_cfg(other, seed=0), [UNSEEDED])
    res = execute(make_cfg(other, seed=1), [UNSEEDED])
    assert statuses(res.run_dir) == ["reused"]


def test_seeded_stage_is_reproducible(tmp_path):
    a = execute(make_cfg(tmp_path / "a", seed=5), [SEEDED])
    b = execute(make_cfg(tmp_path / "b", seed=5), [SEEDED])
    out = [(Path(manifest(r.run_dir)["stages"][0]["output"]) / "r.txt").read_text() for r in (a, b)]
    assert out[0] == out[1]


def test_failing_stage_leaves_no_output_and_records_the_error(tmp_path):
    good = execute(make_cfg(tmp_path), [ONE])
    res = execute(make_cfg(tmp_path), [ONE, BAD, THREE])

    assert res.status == "failed"
    m = manifest(res.run_dir)
    assert m["status"] == "failed"
    assert statuses(res.run_dir) == ["reused", "failed", "skipped"]
    error = m["stages"][1]["error"]
    assert error["type"] == "ValueError"
    assert "boom" in error["message"]
    assert "three" not in CALLS
    bad_dir = tmp_path / "cache" / "bad"
    assert not bad_dir.exists() or list(bad_dir.iterdir()) == []
    assert (tmp_path / "runs" / "latest").resolve() == good.run_dir.resolve()
    assert "boom" in (res.run_dir / "run.log").read_text()


def test_from_requires_cached_upstream_and_creates_no_run(tmp_path):
    with pytest.raises(RunnerError, match="one"):
        execute(make_cfg(tmp_path), [ONE, TWO], from_stage="two")
    assert not (tmp_path / "runs").exists()


def test_from_and_to_select_a_section(tmp_path):
    execute(make_cfg(tmp_path), [ONE, TWO])

    res = execute(make_cfg(tmp_path), [ONE, TWO], from_stage="two", force=True)
    assert CALLS == ["one", "two", "two"]
    assert statuses(res.run_dir) == ["reused", "succeeded"]

    res = execute(make_cfg(tmp_path, a=5), [ONE, TWO], to_stage="one")
    assert CALLS == ["one", "two", "two", "one"]
    assert statuses(res.run_dir) == ["succeeded", "not_run"]


@pytest.mark.parametrize(
    ("stages", "kwargs", "message"),
    [
        ([ONE, ONE], {}, "duplicate"),
        ([TWO], {}, "one"),
        ([Stage("x", lambda ctx: None, config_sections=("missing",))], {}, "missing"),
        ([Stage("x", lambda ctx: None, config_sections=("run",))], {}, "run"),
        ([ONE, TWO], {"from_stage": "nope"}, "nope"),
        ([ONE, TWO], {"to_stage": "nope"}, "nope"),
        ([ONE, TWO], {"from_stage": "two", "to_stage": "one"}, "after"),
    ],
)
def test_invalid_pipeline_or_selection_is_rejected_before_any_work(
    tmp_path, stages, kwargs, message
):
    with pytest.raises(RunnerError, match=message):
        execute(make_cfg(tmp_path), stages, **kwargs)
    assert not (tmp_path / "runs").exists()
    assert CALLS == []


def test_dirty_tree_marks_the_run_provisional(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "git_state", lambda root: ("abc123", True))
    m = manifest(execute(make_cfg(tmp_path), [ONE]).run_dir)
    assert m["provisional"]["flag"] is True
    assert any("uncommitted" in r for r in m["provisional"]["reasons"])
    assert any("uncommitted" in g for g in m["reproducibility_gaps"])


def test_provisional_config_marks_the_run_provisional(tmp_path):
    m = manifest(execute(make_cfg(tmp_path, provisional=True), [ONE]).run_dir)
    assert m["provisional"]["flag"] is True
    assert any("configuration" in r for r in m["provisional"]["reasons"])


def test_clean_run_is_not_provisional(tmp_path):
    m = manifest(execute(make_cfg(tmp_path), [ONE]).run_dir)
    assert m["provisional"] == {"flag": False, "reasons": []}


def test_empty_pipeline_still_writes_a_record(tmp_path):
    res = execute(make_cfg(tmp_path), [])
    assert res.status == "succeeded"
    assert manifest(res.run_dir)["stages"] == []


DATA = {"v": 1}


def _record_root(ctx):
    CALLS.append(str(ctx.data_root))


def test_data_key_is_part_of_the_cache_key(tmp_path):
    stage = Stage("d", lambda ctx: None, data_key=lambda cfg: dict(DATA))
    first = execute(make_cfg(tmp_path), [stage])
    DATA["v"] = 2
    try:
        second = execute(make_cfg(tmp_path), [stage])
    finally:
        DATA["v"] = 1
    keys = [manifest(r.run_dir)["stages"][0]["key"] for r in (first, second)]
    assert keys[0] != keys[1]
    assert statuses(second.run_dir) == ["succeeded"]


def test_failing_data_key_is_rejected_before_any_work(tmp_path):
    def broken(cfg):
        raise FileNotFoundError("no manifest")

    with pytest.raises(RunnerError, match="no manifest"):
        execute(make_cfg(tmp_path), [Stage("d", lambda ctx: None, data_key=broken)])
    assert not (tmp_path / "runs").exists()


def test_stage_receives_the_data_root(tmp_path):
    execute(make_cfg(tmp_path), [Stage("r", _record_root)])
    assert CALLS == [str(tmp_path)]


def test_input_data_identity_is_recorded_with_the_run_and_the_output(tmp_path):
    stage = Stage("d", lambda ctx: None, data_key=lambda cfg: {"2025-05-01": ["sha", 7]})
    res = execute(make_cfg(tmp_path), [stage])
    m = manifest(res.run_dir)
    assert m["inputs"] == [{"stage": "d", "data": {"2025-05-01": ["sha", 7]}}]
    stage_json = json.loads((Path(m["stages"][0]["output"]) / "_stage.json").read_text())
    assert stage_json["data"] == {"2025-05-01": ["sha", 7]}
