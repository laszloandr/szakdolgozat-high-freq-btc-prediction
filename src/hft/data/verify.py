"""Re-open a written day file and check it against what the conversion reported."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hft.data.schema import book_schema


def verify_day(path: Path, expected_rows: int, levels: int) -> list[str]:
    """Problems found; an empty list means the file is complete and well-formed.

    Checks: the file opens, the schema is exactly the expected one, the row count equals the
    number of rows the conversion emitted, and both timestamps are non-decreasing.
    """
    try:
        file = pq.ParquetFile(path)
    except (OSError, pa.ArrowException) as exc:
        return [f"cannot open {path}: {exc}"]
    problems = []
    expected = book_schema(levels)
    if not file.schema_arrow.equals(expected):
        problems.append(f"schema differs from the expected {levels}-level schema")
    rows = file.metadata.num_rows
    if rows != expected_rows:
        problems.append(f"{rows} rows, expected {expected_rows}")
    columns = [c for c in ("ts", "cts") if c in file.schema_arrow.names]
    table = file.read(columns=columns)
    for name in columns:
        values = table.column(name).cast(pa.int64()).to_numpy()
        if values.size > 1 and bool((np.diff(values) < 0).any()):
            problems.append(f"{name} out of order")
    return problems
