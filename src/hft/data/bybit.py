"""Where Bybit publishes its historical order book days (docs/project/bybit-format-notes.md)."""

from datetime import date


def raw_name(day: date, symbol: str, depth: int, *, zipped: bool) -> str:
    """`2025-05-01_BTCUSDT_ob200.data.zip` as served; the browser may save the unzipped `.data`."""
    return f"{day:%Y-%m-%d}_{symbol}_ob{depth}.data" + (".zip" if zipped else "")


def day_url(base_url: str, market: str, symbol: str, day: date, depth: int) -> str:
    return f"{base_url.rstrip('/')}/{market}/{symbol}/{raw_name(day, symbol, depth, zipped=True)}"
