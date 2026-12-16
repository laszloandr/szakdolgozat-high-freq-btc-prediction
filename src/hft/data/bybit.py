"""Everything that is Bybit's: where the archive publishes a day, how a message is written, how the
update ids continue (docs/project/bybit-format-notes.md). Spot and linear perpetual days share the
format; they differ in the address and, by date, in the published depth.
"""

import json
from datetime import date
from typing import Literal

from hft.data.messages import Message, ReconstructError

SnapshotKind = Literal["opening", "restatement", "restart", "resync"]


def raw_name(day: date, symbol: str, depth: int, *, zipped: bool) -> str:
    """`2025-05-01_BTCUSDT_ob200.data.zip` as served; the browser may save the unzipped `.data`."""
    return f"{day:%Y-%m-%d}_{symbol}_ob{depth}.data" + (".zip" if zipped else "")


def day_url(base_url: str, market: str, symbol: str, day: date, depth: int) -> str:
    return f"{base_url.rstrip('/')}/{market}/{symbol}/{raw_name(day, symbol, depth, zipped=True)}"


def parse_message(line: bytes) -> Message:
    try:
        m = json.loads(line)
        d = m["data"]
        kind = m["type"]
        if kind not in ("snapshot", "delta"):
            raise ValueError(f"unknown type {kind!r}")
        return Message(
            kind, int(m["ts"]), int(m["cts"]), int(d["u"]), int(d["seq"]), d["b"], d["a"]
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise ReconstructError(f"malformed line ({exc!r}): {line[:200]!r}") from exc


def continues(u: int, previous: int) -> bool:
    """Whether a delta with update id `u` directly follows the message with id `previous`."""
    return u == previous + 1


def snapshot_kind(u: int, previous: int | None) -> SnapshotKind:
    """What a snapshot means, from its update id (see `hft.data.reconstruct`)."""
    if previous is None:
        return "opening"
    if u == previous:
        return "restatement"
    return "restart" if u == 1 else "resync"
