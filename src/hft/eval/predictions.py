"""Stored predictions: one row per decision point, with its own time (D14).

Columns: `ts` (decision time, ns), `day` (days since 1970), `block`, `y` (-1 without a label),
`mid2` (half-ticks), `change` (realised, half-ticks over the horizon; null without one), and for a
network the raw logits and the probabilities. Everything downstream (utility, selective prediction,
clusters, calibration) is computed from these rows, so none of it needs a model again.
"""

from pathlib import Path

import numpy as np
import polars as pl

from hft.datasets.windows import Points, WindowDataset
from hft.models.base import Forecast

DAY_NS = 86_400_000_000_000
SCORES = ("down", "flat", "up")


def points_frame(ds: WindowDataset, points: Points) -> pl.DataFrame:
    """The points with what is known about them: their state, and what happened afterwards."""
    state, outcome = ds.state(*points), ds.outcome(*points)
    return pl.DataFrame(
        {
            "ts": state.ts,
            "day": (state.ts // DAY_NS).astype(np.int32),
            "block": state.block,
            "y": outcome.y.astype(np.int8),
            "mid2": state.mid2,
            "change": pl.Series(outcome.change).set(pl.Series(~outcome.exists), None),
        }
    )


def with_forecast(frame: pl.DataFrame, f: Forecast) -> pl.DataFrame:
    """The points with a network's output, refused unless the times agree row by row."""
    if f.logits is None or f.ts is None:
        raise ValueError("only a network's forecast has logits and times")
    if not np.array_equal(f.ts, frame["ts"].to_numpy()):
        raise ValueError("the forecast's decision times are not those of the points (D14)")
    p = np.exp(f.log_proba)
    return frame.with_columns(
        *(pl.Series(f"logit_{c}", f.logits[:, i]) for i, c in enumerate(SCORES)),
        *(pl.Series(f"p_{c}", p[:, i].astype(np.float32)) for i, c in enumerate(SCORES)),
    )


def write(frame: pl.DataFrame, path: Path) -> None:
    """Atomic: a reader never finds half a file."""
    tmp = path.with_name(path.name + ".tmp")
    frame.write_parquet(tmp, compression="zstd")
    tmp.replace(path)


def logits(frame: pl.DataFrame) -> np.ndarray:
    return frame.select([f"logit_{c}" for c in SCORES]).to_numpy()


def move_bps(frame: pl.DataFrame) -> np.ndarray:
    """The realised return over the horizon in bps; NaN where it does not exist."""
    change = frame["change"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    return change / frame["mid2"].to_numpy() * 1e4
