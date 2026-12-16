"""What every exchange module turns its raw lines into: one order book message.

The reconstruction (`hft.data.reconstruct`) sees only this. Where a day is published, how a line is
written and how update ids continue belong to the exchange's own module (`hft.data.bybit`).
"""

from dataclasses import dataclass
from typing import Literal

from hft.data.book import Level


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
