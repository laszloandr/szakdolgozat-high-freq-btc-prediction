"""The `features` stage: per-day grid cache, per-day statistics and diagnostics (ADR 0002 A9).

Output, under the stage's cache directory:

    meta.json                  column names and order, tick, grid, depth, gap threshold, schema
    date=YYYY-MM-DD/<col>.npy  ts, block, price, size, net_ofi, absolute_ofi_sum, net_ofi_deep,
                               update_count, book_age_ms (data-contract.md, "Feature cache")
    stats/YYYY-MM-DD.json      moments of every representation over the day's usable points
    diag/YYYY-MM-DD.json       descriptive per-day diagnostics (counts, quantiles)

Days are processed in order, one at a time in memory. Nothing is normalised here; the z-score is
applied when samples are read (phase 5), with `hft.features.normalize.stats_for`.
"""

import json
import shutil
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hft.config import Config, FeaturesConfig
from hft.features.grid import DayGrid, build_day, level_names
from hft.features.normalize import Moments, ZeroSigmaError, day_stats, stats_for
from hft.features.represent import AUX_COLUMNS
from hft.runner import Stage, StageContext
from hft.runner.record import write_json

SCHEMA_VERSION = 2  # 2: net_ofi_deep (decision 26)
CACHE_COLUMNS = (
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
# bytes per grid point: ts 8, block 4, price 4 per column, size 4 per column, 5 aggregates of 4
_FIXED_BYTES = 8 + 4 + 5 * 4


class FeatureError(RuntimeError):
    """The input store or the disk does not allow the stage to run."""


def feature_days(f: FeaturesConfig) -> list[date]:
    return [f.start + timedelta(days=i) for i in range((f.end - f.start).days + 1)]


def store_dir(data_root: Path, f: FeaturesConfig) -> Path:
    return data_root / "lob" / f.book


def input_identity(cfg: Config) -> dict[str, Any]:
    """Each day's raw sha256, Parquet size and converting run from its manifest; every day must be
    verified."""
    f = cfg.features
    if f is None:
        raise FeatureError("the features section is not set")
    root = store_dir(cfg.run.data_root, f)
    identity: dict[str, Any] = {}
    for day in feature_days(f):
        path = root / "_manifest" / f"{day:%Y-%m-%d}.json"
        if not path.is_file():
            raise FeatureError(f"{day}: no manifest at {path}; ingest the day first")
        m = json.loads(path.read_text())
        status = m.get("status", {})
        if not status.get("verified") or status.get("failed"):
            raise FeatureError(f"{day}: not verified in {path}")
        identity[f"{day:%Y-%m-%d}"] = [
            m["raw"]["sha256"],
            m["conversion"]["parquet_bytes"],
            m.get("runs", {}).get("converted"),  # changes with every re-conversion of the day
        ]
    return identity


def _bytes_needed(f: FeaturesConfig, n_days: int) -> int:
    points = 86_400_000 // f.grid_ms + 1
    per_point = _FIXED_BYTES + 2 * f.depth * 4 * 2
    return points * per_point * n_days


def _read_day(path: Path, depth: int) -> pl.DataFrame:
    cols = ["ts", "valid", "segment"] + level_names(depth, "price") + level_names(depth, "size")
    return pl.read_parquet(path, columns=cols)


def _arrays(g: DayGrid) -> dict[str, np.ndarray]:
    return {
        "ts": g.ts_ns,
        "block": g.block,
        "price": g.price,
        "size": g.size,
        "net_ofi": g.net_ofi,
        "absolute_ofi_sum": g.absolute_ofi_sum,
        "net_ofi_deep": g.net_ofi_deep,
        "update_count": g.update_count,
        "book_age_ms": g.book_age_ms,
    }


def _quantiles(x: np.ndarray) -> dict[str, float] | None:
    if len(x) == 0:
        return None
    q = np.quantile(x, [0.0, 0.01, 0.5, 0.99, 1.0])
    return {
        "min": float(q[0]),
        "q01": float(q[1]),
        "median": float(q[2]),
        "q99": float(q[3]),
        "max": float(q[4]),
        "mean": float(x.mean()),
    }


def deep_ofi_sums(g: DayGrid) -> dict[str, float]:
    """Sums over the usable points for ADR 0002 C3: the moments of `net_ofi` (x) and
    `net_ofi_deep` (y) for their correlation, and how much of `|net_ofi_deep|` falls in intervals
    in which a best price moved. Pooled over days by the feature report."""
    usable = g.block >= 0
    x = g.net_ofi[usable].astype(np.float64)
    y = g.net_ofi_deep[usable].astype(np.float64)
    moved = g.top_moves[usable] > 0
    return {
        "n": float(usable.sum()),
        "sx": float(x.sum()),
        "sy": float(y.sum()),
        "sxx": float((x * x).sum()),
        "syy": float((y * y).sum()),
        "sxy": float((x * y).sum()),
        "abs_y": float(np.abs(y).sum()),
        "abs_y_moved": float(np.abs(y[moved]).sum()),
        "moved": float(moved.sum()),
        "abs_msg": g.deep_abs_msg,
        "abs_msg_moved": g.deep_abs_msg_moved,
    }


def diagnostics(g: DayGrid) -> dict[str, Any]:
    usable = g.block >= 0
    span_s = (g.ts_ns[-1] - g.ts_ns[0]) / 1e9 if len(g.ts_ns) > 1 else 0.0
    return {
        "rows": g.rows,
        "gaps": g.gaps,
        "grid_points": int(len(g.block)),
        "usable_points": int(usable.sum()),
        "blocks": int(len(np.unique(g.block[usable]))),
        "messages_per_s": g.rows / span_s if span_s else None,
        "update_count": _quantiles(g.update_count[usable].astype(float)),
        "top10_changes": _quantiles(g.top10_changes[usable].astype(float)),
        "book_age_ms": _quantiles(g.book_age_ms[usable].astype(float)),
        "net_ofi": _quantiles(g.net_ofi[usable].astype(float)),
        "absolute_ofi_sum": _quantiles(g.absolute_ofi_sum[usable].astype(float)),
        "net_ofi_deep": _quantiles(g.net_ofi_deep[usable].astype(float)),
        "deep_ofi_sums": deep_ofi_sums(g),
    }


def run(ctx: StageContext) -> None:
    f: FeaturesConfig = ctx.config["features"]  # type: ignore[assignment]
    store = store_dir(ctx.data_root, f)
    days = feature_days(f)
    need = _bytes_needed(f, len(days))
    free = shutil.disk_usage(ctx.output_dir).free
    if need >= free:
        raise FeatureError(f"the cache needs up to {need / 1e9:.1f} GB; {free / 1e9:.1f} GB free")
    ctx.log.info("%d day(s), up to %.1f GB, %.1f GB free", len(days), need / 1e9, free / 1e9)

    (ctx.output_dir / "stats").mkdir()
    (ctx.output_dir / "diag").mkdir()
    scale = None
    for i, day in enumerate(days):
        g = build_day(
            _read_day(store / f"{day:%Y-%m-%d}.parquet", f.depth),
            day,
            grid_ms=f.grid_ms,
            gap_max_ms=f.gap_max_ms,
            tick=f.tick,
            depth=f.depth,
        )
        scale = g.scale
        arrays = _arrays(g)
        out = ctx.output_dir / f"date={day:%Y-%m-%d}"
        out.mkdir()
        for name in CACHE_COLUMNS:
            np.save(out / f"{name}.npy", arrays[name])
        stats = day_stats(arrays, g.scale)
        write_json(
            ctx.output_dir / "stats" / f"{day:%Y-%m-%d}.json",
            {k: m.to_dict() for k, m in stats.items()},
        )
        write_json(ctx.output_dir / "diag" / f"{day:%Y-%m-%d}.json", diagnostics(g))
        if (i + 1) % 25 == 0 or i + 1 == len(days):
            ctx.log.info("day %s done (%d/%d)", day, i + 1, len(days))

    _check_level_sigma(ctx.output_dir, days, f.norm_days)
    write_json(
        ctx.output_dir / "meta.json",
        {
            "schema_version": SCHEMA_VERSION,
            "columns": list(CACHE_COLUMNS),
            "price_columns": level_names(f.depth, "price"),
            "size_columns": level_names(f.depth, "size"),
            "aux_columns": list(AUX_COLUMNS),
            "tick": f.tick,
            "ticks_per_unit": scale,
            "grid_ms": f.grid_ms,
            "depth": f.depth,
            "gap_max_ms": f.gap_max_ms,
            "days": [f"{d:%Y-%m-%d}" for d in days],
        },
    )


def _check_level_sigma(out: Path, days: list[date], k: int) -> None:
    """Decision 15: a zero or non-finite level-block σ over D-k … D-1 is a data error; fail now
    rather than when samples are read."""
    by_day = {
        d: {
            key: Moments.from_dict(v)
            for key, v in _load_json(out / "stats" / f"{d:%Y-%m-%d}.json").items()
        }
        for d in days
    }
    for d in days[k:]:
        for key, m in stats_for(d, by_day, k).items():
            if key.startswith(("price:", "size:")) and not (np.isfinite(m.std) and m.std > 0):
                raise ZeroSigmaError(f"{d}: {key} σ is {m.std} over the previous {k} days")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def load_day(cache_dir: Path, day: date) -> dict[str, np.ndarray]:
    """The cache arrays of one day as read-only memmaps."""
    d = cache_dir / f"date={day:%Y-%m-%d}"
    return {name: np.load(d / f"{name}.npy", mmap_mode="r") for name in CACHE_COLUMNS}


FEATURES = Stage(
    "features",
    run,
    config_sections=("features",),
    code=(
        "hft.features.stage",
        "hft.features.grid",
        "hft.features.events",
        "hft.features.represent",
        "hft.features.normalize",
        "hft.data.gaps",
        "hft.config",
    ),
    data_key=input_identity,
)
