"""Synthetic per-message order book days in the store schema, for feature tests. No real data.

`rows(...)` builds a polars frame with the Parquet day schema (`hft.data.schema`); `write_day`
stores it, with a minimal manifest, where the features stage expects a verified day.
"""

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hft.data.schema import book_schema

LEVELS = 10
TICK = 0.1
BOOK = "bybit-spot-BTCUSDT"


def midnight_ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def book_row(
    bid0: float,
    ask0: float,
    bid_sizes: list[float] | None = None,
    ask_sizes: list[float] | None = None,
) -> dict[str, float]:
    """A 10-level book with one-tick steps away from the given best prices."""
    bid_sizes = bid_sizes or [1.0 + i for i in range(LEVELS)]
    ask_sizes = ask_sizes or [1.0 + i for i in range(LEVELS)]
    row: dict[str, float] = {}
    for i in range(LEVELS):
        row[f"bid_{i}_price"] = round(bid0 - i * TICK, 1)
        row[f"bid_{i}_size"] = bid_sizes[i]
        row[f"ask_{i}_price"] = round(ask0 + i * TICK, 1)
        row[f"ask_{i}_size"] = ask_sizes[i]
    return row


def frame(
    day: date,
    ts_ms: list[int],
    books: list[dict[str, float]],
    *,
    valid: list[bool] | None = None,
    segment: list[int] | None = None,
) -> pl.DataFrame:
    """Rows at `ts_ms` milliseconds after midnight of `day`, one book per row."""
    n = len(ts_ms)
    base = midnight_ms(day)
    data: dict[str, Any] = {
        "ts": [base + t for t in ts_ms],
        "cts": [base + t - 2 for t in ts_ms],
        "u": list(range(1, n + 1)),
        "seq": list(range(1, n + 1)),
        "valid": valid if valid is not None else [True] * n,
        "segment": segment if segment is not None else [0] * n,
    }
    schema = book_schema(LEVELS)
    for name in schema.names[6:]:
        data[name] = [b[name] for b in books]
    return pl.from_arrow(_table(data, schema))  # type: ignore[return-value]


def _table(data: dict[str, Any], schema):
    import pyarrow as pa

    return pa.Table.from_pydict(data, schema=schema)


def random_day(
    day: date, *, seconds: int = 600, step_ms: int = 150, seed: int = 0, price: float = 60_000.0
):
    """A random walk book: a row every ~`step_ms`, best prices moving by whole ticks."""
    rng = np.random.default_rng(seed)
    t = 1_000
    ts, books = [], []
    mid_ticks = int(round(price / TICK))
    while t < seconds * 1000:
        mid_ticks += int(rng.integers(-1, 2))
        bid0 = mid_ticks * TICK
        sizes_b = [round(float(rng.uniform(0.01, 3.0)), 6) for _ in range(LEVELS)]
        sizes_a = [round(float(rng.uniform(0.01, 3.0)), 6) for _ in range(LEVELS)]
        books.append(book_row(round(bid0, 1), round(bid0 + TICK, 1), sizes_b, sizes_a))
        ts.append(t)
        t += int(rng.integers(step_ms // 2, step_ms * 3 // 2 + 1))
    return frame(day, ts, books)


def store_dir(data_root: Path) -> Path:
    return data_root / "lob" / BOOK


def write_day(data_root: Path, day: date, df: pl.DataFrame) -> Path:
    """Write a day file and a manifest that marks it verified."""
    out = store_dir(data_root)
    (out / "_manifest").mkdir(parents=True, exist_ok=True)
    path = out / f"{day:%Y-%m-%d}.parquet"
    df.write_parquet(path)
    manifest = {
        "day": f"{day:%Y-%m-%d}",
        "raw": {"sha256": hashlib.sha256(f"raw-{day}".encode()).hexdigest()},
        "conversion": {"parquet_bytes": path.stat().st_size},
        "status": {"verified": "2026-01-01T00:00:00+00:00", "failed": None},
        "runs": {"converted": "20260101T000000Z-000000"},
    }
    (out / "_manifest" / f"{day:%Y-%m-%d}.json").write_text(json.dumps(manifest))
    return path


def write_days(data_root: Path, start: date, n: int, **kw: Any) -> list[date]:
    days = [start + timedelta(days=i) for i in range(n)]
    for i, d in enumerate(days):
        write_day(data_root, d, random_day(d, seed=i, **kw))
    return days


SMOKE_START = date(2025, 5, 1)
SMOKE_DAYS = 14  # configs/smoke.yaml: features 2025-05-01 … 2025-05-14


def write_smoke_days(data_root: Path) -> list[date]:
    """The synthetic days `configs/smoke.yaml` reads: two minutes of book per day."""
    return write_days(data_root, SMOKE_START, SMOKE_DAYS, seconds=120)


if __name__ == "__main__":
    import sys

    write_smoke_days(Path(sys.argv[1]).expanduser().absolute())
