"""Synthetic feature and label caches, written directly, for the dataset tests (phase 5).

The layout is the one the `features` and `labels` stages write (data-contract.md): per day one
`.npy` per column, `meta.json`, `stats/D.json` from `hft.features.normalize.day_stats`, and the
label cache with its `meta.json` and `_stage.json`. Block ids follow the grid rules: points
inside a hole are -1, and the first point of every block is -1 (edge rule) while it keeps its book.
"""

import json
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from hft.config import (
    Config,
    DatasetConfig,
    FeaturesConfig,
    LabelsConfig,
    RunConfig,
    SplitsConfig,
)
from hft.features.normalize import day_stats
from hft.features.represent import MODEL_AUX, mid_half_ticks
from hft.labels.forward import ENCODING, horizon_steps, labels

GRID_MS = 200
GRID_NS = GRID_MS * 1_000_000
SCALE = 10  # ticks per unit, tick 0.1
DEPTH = 10
FEATURE_KEY = "f" * 64
LABEL_KEY = "l" * 64
FLOORS = {
    "mid_return": 5.6e-6,
    "obi_l1": 0.250,
    "obi_l10": 0.176,
    "net_ofi": 0.088,
    "absolute_ofi_sum": 0.078,
    "net_ofi_deep": 0.179,
}
COLUMNS = (
    "ts",
    "block",
    "price",
    "size",
    "net_ofi",
    "absolute_ofi_sum",
    "net_ofi_deep",
    "update_count",
    "book_age_ms",
)
FIRST = date(2025, 5, 1)
LAST = date(2025, 5, 14)


def days() -> list[date]:
    return [FIRST + timedelta(days=i) for i in range((LAST - FIRST).days + 1)]


def config(
    root: Path,
    *,
    window: int = 10,
    stride: int = 5,
    price: str = "raw",
    volume: str = "raw",
    aux: tuple[str, ...] = (),
    horizon_s: float = 1.0,
    seed: int = 0,
    floors: dict[str, float] | None = None,
    chunk_days: int = 2,
) -> Config:
    return Config(
        run=RunConfig(name="t", seed=seed, data_root=root, device="cpu"),
        features=FeaturesConfig(
            book="b",
            start=FIRST,
            end=LAST,
            grid_ms=GRID_MS,
            depth=DEPTH,
            gap_max_s=2.0,
            norm_days=5,
            tick=0.1,
        ),
        splits=SplitsConfig(
            embargo_days=1,
            warmup=(date(2025, 5, 1), date(2025, 5, 5)),
            train=(date(2025, 5, 6), date(2025, 5, 9)),
            val=(date(2025, 5, 11), date(2025, 5, 11)),
            test=(date(2025, 5, 13), date(2025, 5, 14)),
        ),
        labels=LabelsConfig(horizon_s=horizon_s, threshold_bps=1.0),
        dataset=DatasetConfig(
            window=window,
            train_stride=stride,
            train_chunk_days=chunk_days,
            threads=0,
            queue_depth=1,
            price=price,
            volume=volume,
            aux=aux,
            sigma_floor=floors or dict(FLOORS),
        ),
    )


def block_ids(
    n: int, holes: Iterable[tuple[int, int]] = (), starts: Iterable[int] = ()
) -> np.ndarray:
    """Block id per grid point: rows in a hole `[a, b)` are -1; a block starts at row 0, after
    every hole and at every row in `starts` (a segment change without a hole); its first point is
    -1 (edge rule)."""
    in_hole = np.zeros(n, bool)
    for a, b in holes:
        in_hole[a:b] = True
    starts = set(starts)
    out = np.full(n, -1, np.int32)
    current, new = -1, True
    for i in range(n):
        if in_hole[i]:
            new = True
            continue
        if new or i in starts:
            current += 1
            new = False
            continue  # first point of the block: -1
        out[i] = current
    return out


def day_arrays(day: date, n: int, block: np.ndarray, seed: int, offset: int = 9) -> dict:
    """One day's cache arrays; the first grid point lies `offset` steps after midnight."""
    rng = np.random.default_rng(seed)
    midnight = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
    ts = midnight * 1_000_000_000 + (offset + np.arange(n, dtype=np.int64)) * GRID_NS
    bid0 = 600_000 + np.cumsum(rng.integers(-2, 3, n))
    spread = rng.integers(1, 3, n)
    price = np.empty((n, 2 * DEPTH), np.int32)
    price[:, 0] = bid0 + spread
    price[:, 1] = bid0
    ask_steps = np.cumsum(rng.integers(1, 4, (n, DEPTH - 1)), axis=1)
    bid_steps = np.cumsum(rng.integers(1, 4, (n, DEPTH - 1)), axis=1)
    price[:, 2::2] = price[:, [0]] + ask_steps
    price[:, 3::2] = price[:, [1]] - bid_steps
    usable = block >= 0
    arrays = {
        "ts": ts,
        "block": block.astype(np.int32),
        "price": price,
        "size": rng.uniform(0.001, 5.0, (n, 2 * DEPTH)).astype(np.float32),
    }
    for name in ("net_ofi", "absolute_ofi_sum", "net_ofi_deep"):
        x = rng.normal(0, 1, n).astype(np.float32)
        if name == "absolute_ofi_sum":
            x = np.abs(x)
        arrays[name] = np.where(usable, x, np.nan).astype(np.float32)
    for name in ("update_count", "book_age_ms"):
        arrays[name] = np.where(usable, rng.integers(0, 3, n), -1).astype(np.int32)
    return arrays


Layout = Callable[[date], tuple[int, np.ndarray]]


def plain(n: int = 300) -> Layout:
    return lambda day: (n, block_ids(n))


def write_caches(
    root: Path,
    layout: Layout | None = None,
    *,
    horizon_s: float = 1.0,
    mutate: Callable[[date, dict], None] | None = None,
) -> tuple[Path, Path]:
    """Write a feature cache and a label cache for every day; return their directories."""
    layout = layout or plain()
    fdir = root / "cache" / "features" / FEATURE_KEY
    ldir = root / "cache" / "labels" / LABEL_KEY
    (fdir / "stats").mkdir(parents=True)
    ldir.mkdir(parents=True)
    steps = horizon_steps(horizon_s, GRID_MS)
    label_days = {}
    for i, day in enumerate(days()):
        n, block = layout(day)
        arrays = day_arrays(day, n, block, seed=i)
        if mutate is not None:
            mutate(day, arrays)
        d = fdir / f"date={day:%Y-%m-%d}"
        d.mkdir()
        for name in COLUMNS:
            np.save(d / f"{name}.npy", arrays[name])
        stats = day_stats(arrays, SCALE)
        (fdir / "stats" / f"{day:%Y-%m-%d}.json").write_text(
            json.dumps({k: m.to_dict() for k, m in stats.items()})
        )
        y = labels(mid_half_ticks(arrays["price"]), arrays["block"], steps, 1.0)
        (ldir / f"date={day:%Y-%m-%d}").mkdir()
        np.save(ldir / f"date={day:%Y-%m-%d}" / "y.npy", y)
        label_days[f"{day:%Y-%m-%d}"] = {"points": n, "first_ts_ns": int(arrays["ts"][0])}
    (fdir / "meta.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "columns": list(COLUMNS),
                "aux_columns": list(MODEL_AUX),
                "tick": 0.1,
                "ticks_per_unit": SCALE,
                "grid_ms": GRID_MS,
                "depth": DEPTH,
                "gap_max_ms": 2000,
                "days": [f"{d:%Y-%m-%d}" for d in days()],
            }
        )
    )
    (ldir / "meta.json").write_text(
        json.dumps(
            {
                "horizon_s": horizon_s,
                "steps": steps,
                "threshold_bps": 1.0,
                "grid_ms": GRID_MS,
                "encoding": ENCODING,
                "days": label_days,
            }
        )
    )
    (ldir / "_stage.json").write_text(
        json.dumps({"stage": "labels", "inputs": {"features": FEATURE_KEY}})
    )
    return fdir, ldir
