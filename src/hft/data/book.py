"""A local limit order book keyed on exact fixed-point integers, never on floats.

Prices and sizes arrive as decimal strings. They are parsed into integers in units of 1e-8, which
is exact for every string with at most 8 decimals; anything else raises instead of rounding. The
observed archive has at most 1 price decimal and 6 size decimals (bybit-format-notes.md).

Delta semantics (Bybit v5): the size replaces the level, size 0 deletes it, an unknown price
inserts it.
"""

from bisect import bisect_left, insort
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# Representation constant, not a tuning value: 8 decimals covers every Bybit spot tick and lot size.
_DECIMALS = 8
_SCALE = 10**_DECIMALS

Level = Sequence[str]  # [price, size] as delivered


class BookError(ValueError):
    """A value cannot be represented exactly, or the input is malformed."""


def parse_fixed(text: str) -> int:
    """Decimal string -> integer number of 1e-8 units, exactly."""
    sign = 1
    body = text
    if body.startswith("-"):
        sign, body = -1, body[1:]
    whole, dot, frac = body.partition(".")
    digits = whole + frac
    if not (whole and digits.isascii() and digits.isdigit()) or (dot and not frac):
        raise BookError(f"not an exact decimal with at most {_DECIMALS} places: {text!r}")
    if len(frac) > _DECIMALS:
        raise BookError(f"more than {_DECIMALS} decimal places: {text!r}")
    return sign * (int(whole) * _SCALE + int(frac.ljust(_DECIMALS, "0")))


def to_float(value: int) -> float:
    """Fixed-point integer -> float64. Correctly rounded, so equal to float() of the source string."""
    return value / _SCALE


@dataclass(frozen=True)
class Applied:
    deleted_missing: int = 0
    nonpositive: int = 0


class _Side:
    def __init__(self) -> None:
        self.sizes: dict[int, int] = {}
        self.keys: list[int] = []  # ascending

    def clear(self) -> None:
        self.sizes.clear()
        self.keys.clear()

    def set(self, price: int, size: int) -> bool:
        """Apply one level. Returns False if it deleted a level that did not exist."""
        if size == 0:
            if price not in self.sizes:
                return False
            del self.sizes[price]
            del self.keys[bisect_left(self.keys, price)]
            return True
        if price not in self.sizes:
            insort(self.keys, price)
        self.sizes[price] = size
        return True


class OrderBook:
    """Full book per side as received. `top(n)` gives bids descending and asks ascending."""

    def __init__(self) -> None:
        self._bids = _Side()
        self._asks = _Side()

    def reset(self, bids: Iterable[Level], asks: Iterable[Level]) -> Applied:
        """Replace the whole book (a snapshot)."""
        self._bids.clear()
        self._asks.clear()
        return self.apply(bids, asks)

    def apply(self, bids: Iterable[Level], asks: Iterable[Level]) -> Applied:
        """Apply delta levels. Non-positive prices and negative sizes are counted and skipped."""
        missing = bad = 0
        for side, levels in ((self._bids, bids), (self._asks, asks)):
            for price_text, size_text in levels:
                price, size = parse_fixed(price_text), parse_fixed(size_text)
                if price <= 0 or size < 0:
                    bad += 1
                elif not side.set(price, size):
                    missing += 1
        return Applied(deleted_missing=missing, nonpositive=bad)

    def top(self, n: int) -> tuple[list[int], list[int], list[int], list[int]]:
        """(bid prices, bid sizes, ask prices, ask sizes); fewer than n entries if the side is thin."""
        bid_prices = self._bids.keys[: -n - 1 : -1]
        ask_prices = self._asks.keys[:n]
        return (
            bid_prices,
            [self._bids.sizes[p] for p in bid_prices],
            ask_prices,
            [self._asks.sizes[p] for p in ask_prices],
        )

    def best(self) -> tuple[int | None, int | None]:
        bid = self._bids.keys[-1] if self._bids.keys else None
        ask = self._asks.keys[0] if self._asks.keys else None
        return bid, ask

    def depth(self) -> tuple[int, int]:
        return len(self._bids.keys), len(self._asks.keys)

    def same_as(self, bids: Iterable[Level], asks: Iterable[Level]) -> bool:
        """Whether the book equals the given full snapshot, value for value."""
        for side, levels in ((self._bids, bids), (self._asks, asks)):
            parsed = {parse_fixed(p): parse_fixed(s) for p, s in levels}
            if parsed != side.sizes:
                return False
        return True
