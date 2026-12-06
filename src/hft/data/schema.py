"""Schema of the per-day top-of-book Parquet files (docs/project/data-contract.md)."""

import pyarrow as pa

KEY_COLUMNS = ("ts", "cts", "u", "seq", "valid", "segment")


def level_columns(levels: int) -> list[str]:
    """`bid_0_price, bid_0_size, …, bid_{n-1}_size, ask_0_price, …`; level 0 is the best."""
    return [
        f"{side}_{i}_{field}"
        for side in ("bid", "ask")
        for i in range(levels)
        for field in ("price", "size")
    ]


def book_schema(levels: int) -> pa.Schema:
    """Timestamps as delivered (ms, UTC), update id, sequence number, validity, segment, levels."""
    stamp = pa.timestamp("ms", tz="UTC")
    return pa.schema(
        [
            pa.field("ts", stamp, nullable=False),
            pa.field("cts", stamp, nullable=False),
            pa.field("u", pa.int64(), nullable=False),
            pa.field("seq", pa.int64(), nullable=False),
            pa.field("valid", pa.bool_(), nullable=False),
            pa.field("segment", pa.int32(), nullable=False),
        ]
        + [pa.field(name, pa.float64()) for name in level_columns(levels)]
    )
