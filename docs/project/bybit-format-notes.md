# Bybit spot order book archive: observed format

Observed on 2026-12-05 by downloading and fully scanning two days, one early and one recent:
2025-05-01 and 2026-12-04, BTCUSDT spot. The scan scripts were exploratory and are not part of the
package. Everything below is observation unless marked as coming from Bybit's v5 documentation.
Later the same day, `hft ingest` converted 2025-09-15, 2026-03-15, 2026-08-15 and 2026-12-02 → 12-04
(section "Added by the first `hft ingest` runs"). The full period was ingested on 2026-12-06
(last section).

## Source and file naming

- One file per UTC day, fetched directly by URL. No session, cookie or one-week window is needed;
  the one-week limit exists only in the web page
  (`https://www.bybit.com/derivatives/en/history-data`).
- URL: `https://quote-saver.bycsi.com/orderbook/spot/{SYMBOL}/{YYYY-MM-DD}_{SYMBOL}_ob{DEPTH}.data.zip`,
  served from S3 behind CloudFront. The unzipped name (`….data`) returns 404.
- The zip holds one member, `{YYYY-MM-DD}_{SYMBOL}_ob{DEPTH}.data`: JSON lines, one message per line.
- The HTTP `etag` equals the MD5 of the zip (checked on 2025-05-01: `bf824f6a…`). It is a
  plain 32-hex value, not a multipart etag.
- `last-modified` is a few minutes after the end of the day (the file is published at about 00:05 UTC
  of the next day).
- 2025-04-30 also exists; 2025-05-01 is therefore not the start of the archive, only the start of
  the chosen period.

| Day | Zip bytes | Unzipped bytes | Lines | Download (≈8 MB/s) |
|---|---|---|---|---|
| 2025-05-01 | 89,240,043 | 472,036,179 | 431,274 | 11 s |
| 2026-12-04 | 160,490,452 | 853,182,098 | 860,975 | 18 s |

HEAD on other days: 2025-04-30 77 MB, 2025-05-15 112 MB, 2026-12-03 171 MB.

## Message schema

Every line in both files has exactly these keys:

```json
{"topic": "orderbook.200.BTCUSDT", "ts": 1746057601148, "type": "delta",
 "data": {"s": "BTCUSDT", "b": [["94165.9", "1.397008"], ...], "a": [["94173", "0.211754"], ...],
          "u": 8921544, "seq": 72499981095},
 "cts": 1746057601143}
```

| Field | Type | Meaning (v5 documentation) | Observed |
|---|---|---|---|
| `topic` | str | `orderbook.{depth}.{symbol}` | constant |
| `type` | str | `snapshot` or `delta` | 2 snapshots per file, the rest deltas |
| `ts` | int, ms | time the system generated the data (push time) | non-decreasing; never backwards |
| `cts` | int, ms | matching-engine timestamp of this book state; correlates with trade `T` | non-decreasing; `ts − cts` is 1–38 ms |
| `data.s` | str | symbol | constant |
| `data.b` / `data.a` | list of `[price, size]` strings | bids / asks | snapshot: 200 levels per side |
| `data.u` | int | update id | deltas: exactly +1 each message |
| `data.seq` | int | cross sequence; larger is later | strictly increasing over deltas |

- Prices have at most 1 decimal and sizes at most 6 decimals in both files. The strings are canonical
  (no trailing zeros after the point, no leading zeros, no padding).
- Delta sizes are absolute: the size replaces the level, `"0"` deletes it, and an unknown price
  inserts it. A delta never deleted a level that was not in the book (0 occurrences).
- The book never held more than 200 levels per side: Bybit deletes the levels that leave the
  200-level window.
- No crossed book, no side with fewer than 10 levels, no non-positive price or size on either day.
- `u = 1` (service restart, v5 documentation) and mid-file snapshots did not occur on these two days.
  Both occur on 2026-12-03 (see the last section).

## How a day starts and ends

- **Start.** Line 1 is a full 200-level snapshot at 00:00:00.947 (2025-05-01) or 00:00:00.600
  (2026-12-04). Its `u` continues from the previous day (8,921,543 and 591,061); there is no restart
  at midnight. The book of day D is therefore established by that opening snapshot. There are no
  messages between 00:00:00.000 and the opening snapshot in day D's file.
- **End.** The last delta and a closing snapshot both carry the same `ts`, `cts`, `u` and `seq`,
  at 00:00:00.948 or 00:00:00.600 of **day D+1**. The closing snapshot equals the book reconstructed
  from the opening snapshot plus every delta, on both days. So the closing snapshot is a free
  end-to-end check of the reconstruction, and it repeats the book state of the last delta.
- Consequence: each file runs from just after midnight D to just after midnight D+1. The fraction of a
  second after midnight D+1 belongs to day D+1 by the clock but is only in day D's file.

## Cadence and gaps

| | 2025-05-01 | 2026-12-04 |
|---|---|---|
| Typical step between messages (`ts`) | 200 ms (199–201) | 100 ms (98–102) |
| Largest step | 799 ms | 600 ms |
| `ts − cts`, median / p99 / max | 5 / 6 / 38 ms | 2 / 4 / 16 ms |

The push interval changed from 200 ms to 100 ms somewhere in the period, which doubles the messages
per day. A fixed number of rows is therefore not a fixed amount of time, and the cadence is not even
constant across the period.

## Memory and time of a scan

A full scan with `json` + `Decimal`-keyed dicts, streaming from the zip, ran in 26 s (2025-05-01) and
48 s (2026-12-04), with a peak RSS of 25–28 MB. No unzipped copy is written to disk.

## Added by the first `hft ingest` runs

- **Service restarts.** 2026-12-03 has two mid-file snapshots, each after a gap of 3.1 s and 3.6 s,
  each with `u = 1`, after which deltas continue at `u = 2`. `seq` keeps increasing across them. The
  book before the gap was consistent (every delta continued the sequence); the snapshot differs from
  it because the market moved during the outage. `hft ingest` therefore compares only restating
  snapshots (same `u` as the previous message) and records restarts separately.
- **Day boundaries.** The closing snapshot of day D equals the opening snapshot of day D+1: the same
  `ts`, `u` and book (checked for 12-02 → 12-03 and 12-03 → 12-04). 2026-12-03 opens at
  00:00:02.208, so day D's file can run up to about 2 s past midnight.
- **Cadence.** Messages sit on a push grid of 200 ms (2025-05-01, 2025-09-15, 2026-03-15: 99 % of
  steps are 200 ms) or 100 ms (2026-08-15, 2026-12-02 → 12-04). A grid interval without a book change
  produces no message: on the quiet 2026-08-15 only 73 % of steps are 100 ms and the day has 533,000
  messages instead of 864,000. The full run dates the switch from 200 ms to 100 ms to 2026-03-19
  (last section).
- **Availability and size.** A HEAD request on every day from 2025-05-01 to 2026-12-04 returned 200
  for all 583 days; together 39.3 GB, 18–171 MB per day, mean 67 MB.
- **No other anomaly** on these seven days: no crossed book, thin side, non-positive value, deletion
  of a missing level, update gap or backwards timestamp; 0 invalid rows.

## Full period (2025-05-01 → 2026-12-04, ingested 2026-12-06)

Taken from the 583 per-day manifests.

| | |
|---|---|
| Days verified | 583 of 583; 22.3 GB of Parquet (13–106 MB per day) |
| Push grid | 200 ms through 2026-03-18 (400,552–431,951 rows a day); 100 ms from 2026-03-19, which is a partial day with 730,649 rows; then 533,265–860,967 rows a day |
| Opening snapshot | 0.02–3.0 s after midnight, median 1.7 s |
| Closing snapshot | Present on every day, and matches the rebuilt book on every day |
| Sequence violations, invalid rows | 0 |
| Crossed book, thin side, non-positive value, deletion of a missing level | 0 |
| Gaps over 2 s | 218 on 90 days. The longest are 142.8 s (2025-06-17), 14.0 s, 13.4 s, 11.0 s and 10.4 s |
| Service restarts (`u = 1`) | 21 on 20 days |
| Resync snapshots (another `u`, not 1) | 12 on 11 days |
| Segments per day | 1 on 554 days, 2 on 26, 3 on 2 (2026-01-08, 2026-12-03) and 4 on 1 (2025-06-17) |
