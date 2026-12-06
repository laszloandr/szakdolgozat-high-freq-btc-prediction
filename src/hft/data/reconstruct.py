"""Replay one day's order book messages in file order and emit one top-of-book row per message.

Validity. A row is valid when the local book is known to equal the exchange's book: after a
snapshot, and as long as every delta continues the sequence. A violation (missing update id,
sequence number not increasing, timestamp going backwards, delta before any snapshot, a value that
cannot be applied) is recorded and makes rows invalid until the next snapshot. Nothing is skipped
or repaired silently.

Continuity rules, observed on the archive and consistent with Bybit's v5 documentation
(bybit-format-notes.md): each delta's `u` is the previous message's `u` + 1, `seq` strictly
increases over deltas, and a snapshot replaces the book whatever its `u`.

Snapshots are classified by their `u` relative to the previous message:
- `opening`: the first message of the file;
- `restatement`: the same `u` as the previous message, so it must equal the local book. This is
  checked (`snapshot_mismatch`). The archive's closing snapshot just after midnight is one, which
  makes it an end-to-end check of the whole day's reconstruction;
- `restart`: `u = 1`, Bybit's service restart (observed after ~3 s outages). The market moved
  during the outage, so the book is replaced without comparison;
- `resync`: any other `u`; replaced without comparison and recorded.

Segments. `segment` numbers the stretches of rows over which the book evolved continuously from one
snapshot. It starts at 0 and grows by one at every snapshot that is not the file's first message and
not a restatement of a known-good book: a service restart, a resync, or the snapshot that restores
the book after a violation. A window or label horizon must stay inside one segment. Time gaps do not
start a segment; they are measured separately on the clock.

Day boundary. Rows are emitted only for messages whose clock lies in [00:00, 24:00) UTC of the day.
Messages outside it are applied (they keep the book right) but not emitted.
"""

import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal

from hft.data.book import Level, OrderBook, to_float

CHECKS = ("crossed_book", "thin_side", "nonpositive", "gap", "delete_missing", "snapshot_mismatch")
SNAPSHOT_KINDS = ("opening", "restatement", "restart", "resync")
_EXAMPLES = 20  # examples kept per check or violation kind
_DAY_MS = 86_400_000


class ReconstructError(ValueError):
    """A line cannot be parsed as an order book message."""


@dataclass(frozen=True, slots=True)
class Message:
    kind: Literal["snapshot", "delta"]
    ts: int
    cts: int
    u: int
    seq: int
    bids: list[Level]
    asks: list[Level]


@dataclass(slots=True)
class Row:
    ts: int
    cts: int
    u: int
    seq: int
    valid: bool
    segment: int
    values: list[float | None]  # bid_0_price, bid_0_size, ..., ask_{n-1}_size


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


@dataclass
class _Counter:
    count: int = 0
    examples: list[dict[str, Any]] = field(default_factory=list)

    def add(self, n: int = 1, **example: Any) -> None:
        self.count += n
        if len(self.examples) < _EXAMPLES:
            self.examples.append(example)

    def as_dict(self) -> dict[str, Any]:
        return {"count": self.count, "examples": self.examples}


class DayReconstructor:
    """Feed it every message of one raw file, in order; it returns a Row for messages in the day."""

    def __init__(
        self, day: date, *, levels: int, clock: Literal["ts", "cts"], gap_max_ms: int
    ) -> None:
        self.start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)
        self.end = self.start + _DAY_MS
        self.levels = levels
        self.clock = clock
        self.gap_max_ms = gap_max_ms
        self.book = OrderBook()
        self._has_book = False
        self._book_ok = False
        self._line = 0
        self._prev: dict[str, int | None] = {"ts": None, "cts": None, "u": None, "seq": None}
        self._prev_emitted: int | None = None
        self.messages = {"total": 0, "snapshot": 0, "delta": 0}
        self.outside = {"before_day": 0, "after_day": 0}
        self.rows = 0
        self.rows_invalid = 0
        self.first: int | None = None
        self.last: int | None = None
        self.checks = {name: _Counter() for name in CHECKS}
        self.violations: dict[str, _Counter] = {}
        self.snapshots = {kind: _Counter() for kind in SNAPSHOT_KINDS}
        self.closing = {"seen": False, "matches": None}
        self.segment = 0

    def _violation(self, kind: str, msg: Message, **detail: Any) -> None:
        self.violations.setdefault(kind, _Counter()).add(line=self._line, ts=msg.ts, **detail)

    def feed(self, msg: Message) -> Row | None:
        self._line += 1
        self.messages["total"] += 1
        self.messages[msg.kind] += 1
        row_ok = True
        prev = self._prev

        for name in ("ts", "cts"):
            before = prev[name]
            if before is not None and getattr(msg, name) < before:
                self._violation(f"{name}_backwards", msg, previous=before)
                row_ok = self._book_ok = False

        t = msg.ts if self.clock == "ts" else msg.cts
        if msg.kind == "snapshot":
            if prev["u"] is None:
                kind = "opening"
            elif msg.u == prev["u"]:
                kind = "restatement"
            else:
                kind = "restart" if msg.u == 1 else "resync"
            self.snapshots[kind].add(line=self._line, ts=msg.ts, u=msg.u, previous_u=prev["u"])
            matches = None
            continuous = kind == "opening" or (
                kind == "restatement" and self._has_book and self._book_ok
            )
            if not continuous:
                self.segment += 1
            if kind == "restatement" and self._has_book and self._book_ok:
                matches = self.book.same_as(msg.bids, msg.asks)
                if not matches:
                    self.checks["snapshot_mismatch"].add(line=self._line, ts=msg.ts)
            if t >= self.end:
                self.closing = {"seen": True, "matches": matches}
            applied = self.book.reset(msg.bids, msg.asks)
            self._has_book = True
            self._book_ok = True  # a snapshot is the exchange's book; only this row may be bad
        else:
            if not self._has_book:
                self._violation("delta_before_snapshot", msg)
                self._book_ok = False
            elif msg.u != prev["u"] + 1:
                self._violation("update_gap", msg, expected=prev["u"] + 1, got=msg.u)
                self._book_ok = False
            if prev["seq"] is not None and msg.seq <= prev["seq"]:
                self._violation("seq_not_increasing", msg, previous=prev["seq"], got=msg.seq)
                self._book_ok = False
            applied = self.book.apply(msg.bids, msg.asks)
        if applied.deleted_missing:
            self.checks["delete_missing"].add(applied.deleted_missing, line=self._line, ts=msg.ts)
        if applied.nonpositive:
            self.checks["nonpositive"].add(applied.nonpositive, line=self._line, ts=msg.ts)
            self._book_ok = False

        prev.update(ts=msg.ts, cts=msg.cts, u=msg.u, seq=msg.seq)
        if t < self.start:
            self.outside["before_day"] += 1
            return None
        if t >= self.end:
            self.outside["after_day"] += 1
            return None
        return self._emit(msg, t, row_ok and self._book_ok)

    def _emit(self, msg: Message, t: int, valid: bool) -> Row:
        bid_p, bid_s, ask_p, ask_s = self.book.top(self.levels)
        if len(bid_p) < self.levels or len(ask_p) < self.levels:
            self.checks["thin_side"].add(ts=msg.ts, bids=len(bid_p), asks=len(ask_p))
        if bid_p and ask_p and bid_p[0] >= ask_p[0]:
            self.checks["crossed_book"].add(
                ts=msg.ts, bid=to_float(bid_p[0]), ask=to_float(ask_p[0])
            )
        if self._prev_emitted is not None and t - self._prev_emitted > self.gap_max_ms:
            self.checks["gap"].add(ts=msg.ts, gap_ms=t - self._prev_emitted)
        self._prev_emitted = t
        self.rows += 1
        self.rows_invalid += not valid
        if self.first is None:
            self.first = t
        self.last = t
        return Row(
            msg.ts,
            msg.cts,
            msg.u,
            msg.seq,
            valid,
            self.segment,
            _flatten(self.levels, bid_p, bid_s) + _flatten(self.levels, ask_p, ask_s),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "clock": self.clock,
            "messages": {**self.messages, "in_day": self.rows, **self.outside},
            "rows": self.rows,
            "rows_invalid": self.rows_invalid,
            "segments": self.segment + 1,
            "first_ts": self.first,
            "last_ts": self.last,
            "violations": {k: v.as_dict() for k, v in self.violations.items()},
            "checks": {k: v.as_dict() for k, v in self.checks.items()},
            "snapshots": {k: v.as_dict() for k, v in self.snapshots.items()},
            "closing_snapshot": dict(self.closing),
        }


def _flatten(n: int, prices: list[int], sizes: list[int]) -> list[float | None]:
    out: list[float | None] = []
    for i in range(n):
        if i < len(prices):
            out += (to_float(prices[i]), to_float(sizes[i]))
        else:
            out += (None, None)
    return out
