"""One day of per-message rows -> the fixed time grid (decision 13; ADR 0002 A1, A7, A9).

Order of operations (ADR 0002 B1): block ids on the rows, per-message OFI inside blocks, then the
grid. Grid points are `midnight + n * grid_ms`, from the first point at or after the day's first
`ts` to the last at or before its last `ts`; every point is kept, so index `j` always means
`first + j * grid_ms`. The value at point `g` is the book after the last row with `ts <= g` (the
last of equal `ts`): a row published by `g`, so nothing from the future.

A point is usable (block >= 0) only if its as-of row is valid, it does not lie inside a step longer
than the gap threshold, and the previous point has the same block (edge rule, decision 22). The
interval `(g - grid_ms, g]` of a usable point therefore lies inside one block, and its aggregates
are defined. Unusable points carry NaN or -1 aggregates, never zeros.
"""

from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from hft.data.gaps import UNUSABLE, block_ids
from hft.features.events import deep_ofi, interval_sums, ofi

LEVEL_SIDES = ("ask", "bid")


def level_names(depth: int, kind: str) -> list[str]:
    """`ask_0_<kind>, bid_0_<kind>, ask_1_<kind>, …`: per level, ask before bid (decision 8)."""
    return [f"{side}_{i}_{kind}" for i in range(depth) for side in LEVEL_SIDES]


def tick_scale(tick: float) -> int:
    """Ticks per unit of price; the tick must be 1 / integer so that ticks / scale is exact."""
    scale = round(1 / tick)
    if scale < 1 or abs(1 / tick - scale) > 1e-9:
        raise ValueError(f"tick {tick} is not 1 / integer")
    return scale


@dataclass
class DayGrid:
    """The grid of one day: the columns of the feature cache plus diagnostics."""

    ts_ns: np.ndarray  # int64, the grid point
    block: np.ndarray  # int32, -1 = unusable
    price: np.ndarray  # int32 [n, 2*depth], ticks, columns `price_names`
    size: np.ndarray  # float32 [n, 2*depth], columns `size_names`
    net_ofi: np.ndarray  # float32
    absolute_ofi_sum: np.ndarray  # float32
    net_ofi_deep: np.ndarray  # float32, levels 1 … depth-1 (decision 26)
    update_count: np.ndarray  # int32, every message in the interval
    book_age_ms: np.ndarray  # int32
    top10_changes: np.ndarray  # int32, diagnostic only: messages that changed the stored levels
    top_moves: np.ndarray  # int32, diagnostic only: messages that moved a best price (ADR 0002 C3)
    scale: int
    price_names: list[str] = field(default_factory=list)
    size_names: list[str] = field(default_factory=list)
    rows: int = 0
    gaps: int = 0
    # diagnostic only (ADR 0002 C3): sum of |OFI_deep| over the messages of usable intervals, and
    # over those of them that moved a best price (where re-indexing can occur)
    deep_abs_msg: float = 0.0
    deep_abs_msg_moved: float = 0.0

    def mid(self) -> np.ndarray:
        """Raw Float64 mid of the as-of row: `(bid_0_price + ask_0_price) / 2` as stored."""
        return (self.price[:, 0] / self.scale + self.price[:, 1] / self.scale) / 2


def _midnight_ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def build_day(
    df: pl.DataFrame, day: date, *, grid_ms: int, gap_max_ms: int, tick: float, depth: int = 10
) -> DayGrid:
    """Resample one day's stored rows (Parquet day schema) onto the grid."""
    if df.height == 0:
        raise ValueError(f"{day}: no rows")
    scale = tick_scale(tick)
    price_names = level_names(depth, "price")
    size_names = level_names(depth, "size")
    if df.select(pl.col(price_names + size_names).null_count().sum()).sum_horizontal().item():
        raise ValueError(f"{day}: missing book levels (thin side); not supported")

    ts = df["ts"].cast(pl.Int64).to_numpy()
    if df.schema["ts"] != pl.Datetime("ms", "UTC"):
        raise ValueError(f"{day}: ts must be Datetime(ms, UTC), got {df.schema['ts']}")
    segment = df["segment"].to_numpy()
    valid = df["valid"].to_numpy()
    raw_price = df.select(price_names).to_numpy()
    ticks_f = np.rint(raw_price * scale)
    if (np.abs(raw_price * scale - ticks_f) > 1e-6).any():
        raise ValueError(f"{day}: a price is not on the {tick} tick grid")
    ticks = ticks_f.astype(np.int64)
    size = df.select(size_names).to_numpy()

    block = block_ids(ts, segment, valid, gap_max_ms)
    v = ofi(ticks[:, 1], size[:, 1], ticks[:, 0], size[:, 0], block)
    v_deep = deep_ofi(ticks, size, block)
    changed = np.zeros(len(ts), bool)
    changed[1:] = (ticks[1:] != ticks[:-1]).any(axis=1) | (size[1:] != size[:-1]).any(axis=1)
    moved = np.zeros(len(ts), bool)
    moved[1:] = (ticks[1:, :2] != ticks[:-1, :2]).any(axis=1)

    midnight = _midnight_ms(day)
    n0 = -(-(int(ts[0]) - midnight) // grid_ms)
    n1 = (int(ts[-1]) - midnight) // grid_ms
    g = midnight + np.arange(n0, n1 + 1, dtype=np.int64) * grid_ms
    idx = np.searchsorted(ts, g, side="right") - 1

    raw_block = block[idx]
    nxt = np.minimum(idx + 1, len(ts) - 1)
    in_gap = (idx + 1 < len(ts)) & (ts[nxt] - ts[idx] > gap_max_ms)
    raw_block = np.where(in_gap, UNUSABLE, raw_block)
    usable = raw_block >= 0
    usable[0] = False
    usable[1:] &= raw_block[1:] == raw_block[:-1]
    grid_block = np.where(usable, raw_block, UNUSABLE).astype(np.int32)

    lo = np.searchsorted(ts, g - grid_ms, side="right")
    hi = idx + 1
    undefined = np.concatenate(([0], np.cumsum(np.isnan(v))))
    if (usable & (undefined[hi] - undefined[lo] > 0)).any():
        raise RuntimeError(f"{day}: a usable interval holds a message without OFI")
    net, absolute = interval_sums(v, lo, hi)
    net_deep, abs_deep = interval_sums(v_deep, lo, hi)  # NaN exactly where v is NaN
    _, abs_deep_moved = interval_sums(np.where(moved, v_deep, 0.0), lo, hi)
    top = np.concatenate(([0], np.cumsum(changed)))
    moves = np.concatenate(([0], np.cumsum(moved)))

    return DayGrid(
        ts_ns=g * 1_000_000,
        block=grid_block,
        price=ticks[idx].astype(np.int32),
        size=size[idx].astype(np.float32),
        net_ofi=np.where(usable, net, np.nan).astype(np.float32),
        absolute_ofi_sum=np.where(usable, absolute, np.nan).astype(np.float32),
        net_ofi_deep=np.where(usable, net_deep, np.nan).astype(np.float32),
        update_count=np.where(usable, hi - lo, -1).astype(np.int32),
        book_age_ms=np.where(usable, g - ts[idx], -1).astype(np.int32),
        top10_changes=np.where(usable, top[hi] - top[lo], -1).astype(np.int32),
        top_moves=np.where(usable, moves[hi] - moves[lo], -1).astype(np.int32),
        scale=scale,
        price_names=price_names,
        size_names=size_names,
        rows=len(ts),
        gaps=int((np.diff(ts) > gap_max_ms).sum()),
        deep_abs_msg=float(abs_deep[usable].sum()),
        deep_abs_msg_moved=float(abs_deep_moved[usable].sum()),
    )
