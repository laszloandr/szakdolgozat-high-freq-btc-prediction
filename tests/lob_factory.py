"""Hand-written Bybit order book messages and day files for tests. No network, no real data."""

import json
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from hft.config import Config, IngestConfig, RunConfig

DAY = date(2025, 5, 1)
DAY_MS = int(datetime(2025, 5, 1, tzinfo=UTC).timestamp() * 1000)
SYMBOL = "BTCUSDT"
DEPTH = 200

Levels = list[tuple[str, str]]


def msg(
    kind: str,
    t: int,
    u: int,
    b: Levels = (),
    a: Levels = (),
    *,
    seq: int | None = None,
    cts: int | None = None,
    day_ms: int = DAY_MS,
) -> dict[str, Any]:
    """One message; `t` is milliseconds after midnight of `day_ms`. `cts` defaults to ts - 2."""
    ts = day_ms + t
    return {
        "topic": f"orderbook.{DEPTH}.{SYMBOL}",
        "ts": ts,
        "type": kind,
        "data": {
            "s": SYMBOL,
            "b": [list(x) for x in b],
            "a": [list(x) for x in a],
            "u": u,
            "seq": 1000 + u if seq is None else seq,
        },
        "cts": ts - 2 if cts is None else cts,
    }


def snap(t: int, u: int, b: Levels, a: Levels, **kw: Any) -> dict[str, Any]:
    return msg("snapshot", t, u, b, a, **kw)


def delta(t: int, u: int, b: Levels = (), a: Levels = (), **kw: Any) -> dict[str, Any]:
    return msg("delta", t, u, b, a, **kw)


def lines(messages: list[dict[str, Any]]) -> list[bytes]:
    return [json.dumps(m, separators=(",", ":")).encode() + b"\n" for m in messages]


BIDS10: Levels = [(f"{100 - i}.5", f"{i + 1}") for i in range(10)]  # 100.5 .. 91.5
ASKS10: Levels = [(f"{101 + i}", f"0.{i + 1}") for i in range(10)]  # 101 .. 110


def good_day(n_deltas: int = 3, day_ms: int = DAY_MS) -> list[dict[str, Any]]:
    """Opening snapshot, a few deltas, and a closing snapshot after midnight equal to the book."""
    out = [snap(600, 10, BIDS10, ASKS10, day_ms=day_ms)]
    for k in range(n_deltas):
        out.append(delta(800 + 200 * k, 11 + k, [("100.5", f"{k + 2}")], day_ms=day_ms))
    bids = [("100.5", f"{n_deltas + 1}")] + BIDS10[1:]
    end = 86_400_000 + 600
    u_last = 10 + n_deltas
    out.append(delta(end, u_last + 1, day_ms=day_ms))
    out.append(snap(end, u_last + 1, bids, ASKS10, day_ms=day_ms))
    return out


def raw_name(day: date, *, zipped: bool = True) -> str:
    return f"{day:%Y-%m-%d}_{SYMBOL}_ob{DEPTH}.data" + (".zip" if zipped else "")


def write_raw(raw_dir: Path, day: date, messages: list[dict[str, Any]], *, zipped=True) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / raw_name(day, zipped=zipped)
    data = b"".join(lines(messages))
    if zipped:
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr(raw_name(day, zipped=False), data)
    else:
        path.write_bytes(data)
    return path


def zip_bytes(day: date, messages: list[dict[str, Any]]) -> bytes:
    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(raw_name(day, zipped=False), b"".join(lines(messages)))
    return buf.getvalue()


def ingest_cfg(tmp_path: Path, **overrides: Any) -> IngestConfig:
    checks = {
        "crossed_book": "fail",
        "thin_side": "warn",
        "nonpositive": "fail",
        "gap": "warn",
        "delete_missing": "warn",
        "snapshot_mismatch": "fail",
    }
    checks.update(overrides.pop("checks", {}))
    download = {
        "base_url": "https://example.invalid/orderbook",
        "workers": 1,
        "max_raw_days": 2,
        "retries": 2,
        "backoff_s": 0.01,
        "timeout_s": 5,
    }
    download.update(overrides.pop("download", {}))
    values: dict[str, Any] = {
        "source": "bybit",
        "market": "spot",
        "symbol": SYMBOL,
        "source_depth": DEPTH,
        "start": DAY,
        "end": DAY,
        "raw_dir": tmp_path / "raw",
        "levels": 10,
        "clock": "ts",
        "gap_max_s": 2.0,
        "min_free_disk_gb": 0,
        "delete_raw": True,
        "download": download,
        "checks": checks,
    }
    values.update(overrides)
    return IngestConfig.model_validate(values)


def full_cfg(tmp_path: Path, **overrides: Any) -> Config:
    return Config(
        run=RunConfig(name="t", seed=0, data_root=tmp_path / "data", device="cpu"),
        ingest=ingest_cfg(tmp_path, **overrides),
    )
