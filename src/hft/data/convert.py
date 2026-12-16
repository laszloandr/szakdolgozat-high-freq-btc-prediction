"""Convert one raw day file into that day's top-of-book Parquet. Knows nothing about the network.

The raw file is streamed line by line, straight out of the zip when it is zipped, so neither the
whole day nor an unzipped copy is ever held in memory or written to disk. Rows are written in row
groups to a temporary file, which is renamed into place only if no check with severity "fail"
fired. A failed day leaves no Parquet behind.
"""

import hashlib
import io
import os
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from hft.config import IngestConfig
from hft.data.book import BookError
from hft.data.bybit import parse_message
from hft.data.messages import ReconstructError
from hft.data.reconstruct import DayReconstructor, Row
from hft.data.schema import book_schema

_ROW_GROUP = 65_536  # rows per Parquet row group: bounds the writer's memory to a few tens of MB
_HASH_CHUNK = 1 << 20


def file_digest(path: Path) -> tuple[int, str]:
    """(size in bytes, sha256 hex) of a file, read in chunks."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


@contextmanager
def open_lines(path: Path) -> Iterator[io.BufferedIOBase]:
    """Yield the raw file's lines as bytes. A `.zip` must hold exactly the expected member."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            member = path.name.removesuffix(".zip")
            if names != [member]:
                raise ReconstructError(
                    f"{path.name}: expected the single member {member}, got {names}"
                )
            with archive.open(member) as f:
                yield f
    else:
        with path.open("rb") as f:
            yield f


class _Batch:
    def __init__(self, schema: pa.Schema) -> None:
        self.schema = schema
        self.rows: list[Row] = []

    def table(self) -> pa.Table:
        rows = self.rows
        columns: list[Any] = [
            [r.ts for r in rows],
            [r.cts for r in rows],
            [r.u for r in rows],
            [r.seq for r in rows],
            [r.valid for r in rows],
            [r.segment for r in rows],
        ]
        columns += [list(c) for c in zip(*(r.values for r in rows), strict=True)]
        return pa.Table.from_arrays(
            [pa.array(c, type=f.type) for c, f in zip(columns, self.schema, strict=True)],
            schema=self.schema,
        )


def convert_day(raw_path: Path, out_path: Path, day: date, cfg: IngestConfig) -> dict[str, Any]:
    """Rebuild the book from `raw_path` and write `out_path`. Returns the day's conversion record.

    The record has `passed`, `failed_checks`, `warnings`, `error` and the reconstruction summary
    (message counts, rows, first/last timestamp, violations, checks).
    """
    size, sha256 = file_digest(raw_path)
    result: dict[str, Any] = {
        "raw": {"path": str(raw_path), "bytes": size, "sha256": sha256},
        "passed": False,
        "failed_checks": [],
        "warnings": [],
        "error": None,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    schema = book_schema(cfg.levels)
    rec = DayReconstructor(
        day, levels=cfg.levels, clock=cfg.clock, gap_max_ms=round(cfg.gap_max_s * 1000)
    )
    try:
        with open_lines(raw_path) as lines, pq.ParquetWriter(tmp, schema, compression="zstd") as w:
            batch = _Batch(schema)
            for line in lines:
                row = rec.feed(parse_message(line))
                if row is not None:
                    batch.rows.append(row)
                    if len(batch.rows) >= _ROW_GROUP:
                        w.write_table(batch.table())
                        batch.rows.clear()
            if batch.rows:
                w.write_table(batch.table())
        result.update(rec.summary())
        severity = cfg.checks.model_dump()
        fired = [name for name, c in result["checks"].items() if c["count"]]
        result["failed_checks"] = [n for n in fired if severity[n] == "fail"]
        result["warnings"] = [n for n in fired if severity[n] == "warn"]
        if result["rows"] == 0:
            result["error"] = "no message falls inside the day"
        elif result["failed_checks"]:
            result["error"] = "failed checks: " + ", ".join(result["failed_checks"])
        else:
            with tmp.open("rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp, out_path)
            result["passed"] = True
    except (ReconstructError, BookError, zipfile.BadZipFile, OSError) as exc:
        result.update(rec.summary())
        result["error"] = f"{type(exc).__name__}: {exc} (after line {rec.messages['total']})"
    finally:
        if tmp.exists():
            tmp.unlink()
    return result
