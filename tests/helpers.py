"""Shared test helpers: a config with two extra sections and stages that record their calls."""

from pathlib import Path

from hft.config import Config, RunConfig, Section
from hft.runner import Stage, StageContext

CALLS: list[str] = []


class Value(Section):
    value: int


class DemoConfig(Config):
    a: Value
    b: Value


def make_cfg(
    root: Path,
    *,
    a: int = 1,
    b: int = 1,
    seed: int = 0,
    name: str = "t",
    provisional: bool = False,
) -> DemoConfig:
    return DemoConfig(
        run=RunConfig(name=name, seed=seed, data_root=root, device="cpu", provisional=provisional),
        a=Value(value=a),
        b=Value(value=b),
    )


def _one(ctx: StageContext) -> None:
    CALLS.append("one")
    (ctx.output_dir / "x.txt").write_text(str(ctx.config["a"].value))


def _two(ctx: StageContext) -> None:
    CALLS.append("two")
    x = (ctx.inputs["one"] / "x.txt").read_text()
    (ctx.output_dir / "y.txt").write_text(x * 2)


def _boom(ctx: StageContext) -> None:
    CALLS.append("bad")
    (ctx.output_dir / "partial.txt").write_text("half written")
    raise ValueError("boom")


def _after_bad(ctx: StageContext) -> None:
    CALLS.append("three")


def _random(ctx: StageContext) -> None:
    import torch

    CALLS.append("rand")
    (ctx.output_dir / "r.txt").write_text(repr(torch.rand(1).item()))


ONE = Stage("one", _one, config_sections=("a",))
TWO = Stage("two", _two, config_sections=("b",), inputs=("one",))
BAD = Stage("bad", _boom, inputs=("one",))
THREE = Stage("three", _after_bad, inputs=("bad",))
SEEDED = Stage("rand", _random, seeded=True)
UNSEEDED = Stage("rand", _random)
