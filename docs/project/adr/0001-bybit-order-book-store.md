# ADR 0001: Bybit spot order book as the only source, stored one row per message

- **Status:** accepted, 2026-12-05. Implemented in phase 2 (PR #3). Full period ingested 2026-12-06.
- **Superseded for new work, 2026-12-16 (ADR 0008):** the project moves to the Binance perpetual and
  second-based data. The store stays as built; no new experiment is planned on it.
- **Deciders:** the developer (values), Claude (implementation).
- **Related:** `implementation-plan.md` phase 2 and decisions 7 and 13; `data-download.md`;
  `data-contract.md`; `bybit-format-notes.md`; known defects D3 and D7.

## Context

The original pipeline read Binance spot order book data from lakeapi. That service was paid, its data
is no longer available, and every number produced from it is invalid anyway (`discovery-report.md`).
The project needs a free, reproducible order book source for BTC-USDT that fits on one laptop and can
be processed one day at a time.

Bybit publishes a free archive of its spot order book: one zip per UTC day, JSON lines with a
200-level snapshot followed by absolute-size deltas (`bybit-format-notes.md`). The 583 days from
2025-05-01 to 2026-12-04 are 39.3 GB of zips.

## Decision

1. **Bybit spot BTCUSDT is the only order book source.** lakeapi, its notebooks and its cache are
   removed. Nothing from the Binance data is compared with the Bybit data.
2. **Ingest runs per day: download → convert → verify → cleanup.** Each component is a separate,
   testable function and a CLI subcommand. `hft ingest run` runs them in date order. Every
   execution is a tracked run.
3. **The book is rebuilt exactly.** Prices are fixed-point integers. Every delta is applied, and each
   day's closing snapshot is compared with the rebuilt book.
4. **One row per message whose `ts` falls inside the UTC day. Nothing is resampled at ingest.** Each
   row stores the top 10 levels per side as float64, plus `ts`, `cts`, `u`, `seq`, `valid` and
   `segment`. That is 46 columns of zstd Parquet, one file per day.
5. **`ts` (Bybit push time) is the clock.** `cts` is kept for information only.
6. **Continuity is explicit.**
   - `valid = false` from a sequence violation until the next snapshot.
   - `segment` increments at every snapshot that breaks continuity: a service restart (`u = 1`), a
     resync, or a recovery after a violation.
   - Windows and horizons must not cross a segment boundary or a gap longer than the gap threshold.
7. **Integrity checks have a configurable severity.**
   - `fail`: crossed book, non-positive value, mismatch between the book and a snapshot that
     restates the same `u`.
   - `warn`: thin side, gap > 2 s, deletion of a level missing from the book.
   - A day with a `fail` gets no Parquet file.
8. **Raw files are deleted only when that is provably safe.** The day must be in the manifest, be
   verified, have a matching sha256, and its Parquet must pass a fresh verification. The file must
   be a regular file inside `raw_dir`. Nothing is deleted by pattern.
9. **Values are set by the developer.**
   - Period: 2025-05-01 → 2026-12-04.
   - Data root `~/hft-data`; raw directory `~/data/lob-raw`.
   - Gap threshold: 2 s.
   - The run stops if free disk falls below 100 GB.
   - 10 levels per side.

## Consequences

- **Outcome of the full run (2026-12-06):**
  - All 583 days are verified and their raw files deleted; 22.3 GB of Parquet.
  - The run took 2 h 51 min with a peak of 550 MB.
  - 0 invalid rows.
  - 90 days carry a `gap` warning.
  - 29 days have more than one segment, at most 4 (2025-06-17).
- **The push grid changes within the period.** It is 200 ms (≈430k rows a day) until 2026-03-18
  and 100 ms (≈800–860k rows a day) from 2026-03-19. A grid interval without a book change produces
  no row. Row counts are therefore not durations. Decision 13 was settled on 2026-12-06: one fixed
  200 ms grid, as-of the last row with `ts ≤ g` (ADR 0002 A1).
- **The conversion choices are final.** Re-converting with more than 10 levels or another layout
  needs a new download (39 GB, roughly 1.5 h).
- **Decision 7's old values no longer apply.** They assumed Binance at ~6.3 rows/s and were
  recalibrated on the 200 ms grid (ADR 0002 A2 and A20, ADR 0003 A6).
- **The archive has no trades.** Traded volume needs a second source (decision 12).
- **The archive can change.** Each day's etag and sha256 are recorded in its manifest.

## Alternatives considered

- **Resample at ingest (for example to 1 s or 2 s).** Rejected for now. It would make the cadence
  decision irreversible once the raw files are gone. Resampling from per-message rows stays possible
  in phase 3.
- **Use `cts` as the clock.** Rejected. `ts` is when the state was published, which is what a trader
  could have seen. `ts − cts` is only 1–38 ms.
- **Keep all 200 levels.** Rejected. It multiplies storage, and the model uses at most 10.
- **Compare every mid-day snapshot with the book.** Rejected after 2026-12-03. A restart snapshot
  (`u = 1`) follows an outage in which the market moved. It is a new segment, not an error.
