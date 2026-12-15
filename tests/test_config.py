from pathlib import Path

import pytest

from hft.config import ConfigError, config_hash, dump_config, load_config

REPO = Path(__file__).resolve().parents[1]

VALID = """
run:
  name: t
  seed: 1
  data_root: {root}
  device: cpu
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_valid_config_loads(tmp_path):
    cfg = load_config(write(tmp_path, VALID.format(root=tmp_path)))
    assert cfg.run.seed == 1
    assert cfg.run.data_root == tmp_path
    assert cfg.run.device == "cpu"
    assert cfg.run.provisional is False


def test_unknown_key_rejected(tmp_path):
    with pytest.raises(ConfigError, match="colour"):
        load_config(write(tmp_path, VALID.format(root=tmp_path) + "  colour: red\n"))


def test_unknown_section_rejected(tmp_path):
    with pytest.raises(ConfigError, match="extra"):
        load_config(write(tmp_path, VALID.format(root=tmp_path) + "extra:\n  a: 1\n"))


def test_wrong_type_rejected(tmp_path):
    with pytest.raises(ConfigError, match="seed"):
        load_config(write(tmp_path, VALID.format(root=tmp_path).replace("seed: 1", "seed: abc")))


def test_missing_data_root_rejected(tmp_path):
    text = VALID.format(root=tmp_path).replace(f"  data_root: {tmp_path}\n", "")
    with pytest.raises(ConfigError, match="data_root"):
        load_config(write(tmp_path, text))


def test_invalid_device_rejected(tmp_path):
    with pytest.raises(ConfigError, match="device"):
        load_config(write(tmp_path, VALID.format(root=tmp_path).replace("cpu", "cuda")))


def test_invalid_yaml_rejected(tmp_path):
    with pytest.raises(ConfigError, match="YAML"):
        load_config(write(tmp_path, "run: [unclosed\n"))


def test_missing_file_rejected(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "nope.yaml")


def test_env_var_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HFT_TEST_ROOT", str(tmp_path / "data"))
    cfg = load_config(write(tmp_path, VALID.format(root="${HFT_TEST_ROOT}")))
    assert cfg.run.data_root == tmp_path / "data"


def test_unset_env_var_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv("HFT_TEST_ROOT", raising=False)
    with pytest.raises(ConfigError, match="HFT_TEST_ROOT"):
        load_config(write(tmp_path, VALID.format(root="${HFT_TEST_ROOT}")))


def test_relative_data_root_becomes_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config(write(tmp_path, VALID.format(root=".smoke")))
    assert cfg.run.data_root == tmp_path / ".smoke"
    assert cfg.run.data_root.is_absolute()


def test_config_hash_ignores_key_order_but_not_values():
    assert config_hash({"a": 1, "b": {"c": 2, "d": 3}}) == config_hash(
        {"b": {"d": 3, "c": 2}, "a": 1}
    )
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_effective_config_round_trips(tmp_path):
    cfg = load_config(write(tmp_path, VALID.format(root=tmp_path)))
    again = load_config(write(tmp_path, dump_config(cfg)))
    assert again == cfg


def test_smoke_config_is_valid_and_provisional(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config(REPO / "configs" / "smoke.yaml")
    assert cfg.run.provisional is True
    assert cfg.run.data_root == tmp_path / ".smoke"


def test_stage_declaring_an_unset_section_is_rejected(tmp_path):
    from hft.config import Config, RunConfig
    from hft.runner import RunnerError, Stage, execute

    cfg = Config(run=RunConfig(name="t", seed=0, data_root=tmp_path, device="cpu"))
    with pytest.raises(RunnerError, match="features"):
        execute(cfg, [Stage("f", lambda ctx: None, config_sections=("features",))])


def test_negative_seed_rejected(tmp_path):
    # the seeded sampling (numpy SeedSequence) refuses negative seeds; fail before any work
    with pytest.raises(ConfigError, match="seed"):
        load_config(write(tmp_path, VALID.format(root=tmp_path).replace("seed: 1", "seed: -1")))
