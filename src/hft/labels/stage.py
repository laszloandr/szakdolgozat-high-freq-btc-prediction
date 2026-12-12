"""The `labels` stage: one label array per day, apart from the feature cache (ADR 0003 C1, C2, C4).

Output, under the stage's cache directory:

    meta.json                horizon, steps, threshold, encoding, grid, class counts per day
    date=YYYY-MM-DD/y.npy    int8 per grid point: DOWN 0, FLAT 1, UP 2, no label -1

Labels are built for every day of the feature cache, val and test included: a deterministic
function of the raw mid with values set from train, not a fit (C2). Reading val or test labels for a
modelling decision stays forbidden; the phase-5 dataset guards the test split, and `meta.json`
holds no class counts for test days (D4). Per day it records the number of points and the first
`ts`, so that phase 5 can check the alignment with the feature cache (D14). The stage joins
`hft.pipeline.STAGES` at the phase-4 gate, once `labels.horizon_s` and `labels.threshold_bps` are
set (C1).
"""

from collections.abc import Mapping

import numpy as np

from hft.config import FeaturesConfig, LabelsConfig, SplitsConfig
from hft.datasets.splits import Split, split_of
from hft.features.represent import mid_half_ticks
from hft.features.stage import feature_days, load_day
from hft.labels.forward import ENCODING, horizon_steps, labels
from hft.runner import Stage, StageContext
from hft.runner.record import write_json


def day_labels(cache: Mapping[str, np.ndarray], steps: int, threshold_bps: float) -> np.ndarray:
    """Labels of one day from its cache arrays; reads only `price` (level-0 ticks) and `block`."""
    return labels(
        mid_half_ticks(np.asarray(cache["price"])), np.asarray(cache["block"]), steps, threshold_bps
    )


def run(ctx: StageContext) -> None:
    f: FeaturesConfig = ctx.config["features"]  # type: ignore[assignment]
    lab: LabelsConfig = ctx.config["labels"]  # type: ignore[assignment]
    s: SplitsConfig = ctx.config["splits"]  # type: ignore[assignment]
    steps = horizon_steps(lab.horizon_s, f.grid_ms)
    per_day = {}
    for day in feature_days(f):
        cache = load_day(ctx.inputs["features"], day)
        y = day_labels(cache, steps, lab.threshold_bps)
        out = ctx.output_dir / f"date={day:%Y-%m-%d}"
        out.mkdir()
        np.save(out / "y.npy", y)
        info: dict[str, object] = {"points": len(y), "first_ts_ns": int(cache["ts"][0])}
        if split_of(s, day) is not Split.TEST:
            info["counts"] = {name: int((y == v).sum()) for name, v in ENCODING.items()}
        per_day[f"{day:%Y-%m-%d}"] = info
    write_json(
        ctx.output_dir / "meta.json",
        {
            "horizon_s": lab.horizon_s,
            "steps": steps,
            "threshold_bps": lab.threshold_bps,
            "grid_ms": f.grid_ms,
            "encoding": ENCODING,
            "days": per_day,
        },
    )


LABELS = Stage(
    "labels",
    run,
    config_sections=("features", "splits", "labels"),
    inputs=("features",),
    code=(
        "hft.labels",
        "hft.features.stage",
        "hft.features.represent",
        "hft.datasets.splits",
        "hft.config",
    ),
)
