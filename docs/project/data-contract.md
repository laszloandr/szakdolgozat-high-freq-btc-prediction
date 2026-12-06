# Data contract

One loader serves every model. A model declares what it needs (`DataSpec`); it never opens a file.

## Storage layout (`run.data_root`, `~/hft-data` for real data)

```
lob/bybit-spot-BTCUSDT/YYYY-MM-DD.parquet       one file per UTC day; the immutable input
lob/bybit-spot-BTCUSDT/_manifest/YYYY-MM-DD.json per-day record: source, raw sha256, checks, status
features/<feature_set>/<config_hash>/date=YYYY-MM-DD/{X.npy,ts.npy,mid.npy,meta.json}
labels/<config_hash>/date=YYYY-MM-DD/{y.npy,meta.json}   separate cache: a label change does not rebuild features
runs/<run_id>/                                   one directory per run (pipeline or ingest)
scratch/                                         ad-hoc output from notebooks; never read by the pipeline
```

- `lob/` is written only by `hft ingest` (`data-download.md`). The raw archive files it is built
  from live in `ingest.raw_dir` (`~/data/lob-raw`) only until their day is verified, then they are
  deleted. The day files are therefore the input of record; rebuilding one needs a new download.
- Everything else is a cache that can be deleted and rebuilt.
- `config_hash` = hash of the resolved feature config (for `features/`) or label config plus the
  feature cache key (for `labels/`). Changing a parameter creates a new directory; nothing is
  overwritten.

## Source

Bybit spot BTCUSDT, from Bybit's public historical archive: one zip of JSON-lines messages per UTC
day, a 200-level book as a snapshot followed by deltas. Observed format, cadence and day boundaries:
`bybit-format-notes.md`. The earlier Binance data from lakeapi is gone and not comparable.

## Day file schema

One row per order book message whose clock falls inside the day, in file order, after that message
has been applied to the full 200-level book. Rows are sorted by time.

| Column | Type | Notes |
|---|---|---|
| `ts` | Datetime(ms, UTC) | **The clock** (decision 2026-12-05). Bybit's push time, as delivered. Non-decreasing. |
| `cts` | Datetime(ms, UTC) | Matching-engine time of the book state, as delivered. 1–38 ms before `ts` on the samples. Informational. |
| `u` | Int64 | Update id. +1 per delta; restarts at 1 after a Bybit service restart. |
| `seq` | Int64 | Cross sequence; strictly increasing over deltas. |
| `valid` | Boolean | False while the local book is not known to equal Bybit's (after a sequence violation, until the next snapshot). |
| `segment` | Int32 | Continuity segment within the day, from 0. Grows by one at a Bybit service restart (`u = 1` snapshot), a resync snapshot, or the snapshot that restores the book after a violation. Not at time gaps. |
| `bid_{i}_price`, `ask_{i}_price` | Float64 | `i` = 0..`levels`-1 (`levels` = 10 in the config), level 0 is best. Null if the side has fewer levels. |
| `bid_{i}_size`, `ask_{i}_size` | Float64 | Base-asset quantity at that level. |

- Column order: `ts, cts, u, seq, valid, segment, bid_0_price, bid_0_size, …, bid_9_size, ask_0_price, …,
  ask_9_size` (`hft.data.schema`).
- Precision: prices (1 decimal) and sizes (up to 6 decimals) are parsed exactly and converted to
  float64 once; float64 holds every delivered value exactly as its nearest double, which round-trips
  to the delivered string.
- Day boundary: a file starts at the day's opening snapshot, 0.02–3.0 s after midnight (median
  1.7 s over the 583 days). The messages between midnight and that snapshot exist only in the
  previous day's archive file and are not emitted anywhere, so every midnight has a hole of up to
  3 s, and `segment` starts again at 0 each day.

Sampling is **irregular and changes over the period**. Bybit pushes on a 200 ms grid up to and
including part of 2026-03-19 and on a 100 ms grid after it, and skips grid intervals without a book
change. Days have 400,552–431,951 rows before the switch and 533,265–860,967 after it (343 million
rows in total). A fixed number of rows is therefore not a fixed amount of time, and not the same
amount of time in different parts of the period. Consumers work on durations, or on a fixed time
grid derived from these rows (decision 13 in `implementation-plan.md`).

**Full period as ingested (2026-12-06; per-day manifests):**
- 583 of 583 days verified, 22.3 GB.
- 0 invalid rows and 0 sequence violations.
- No crossed book, thin side, non-positive value or deletion of a missing level.
- The closing snapshot matches the rebuilt book on every day.
- 218 gaps over 2 s on 90 days, the longest 142.8 s (2025-06-17).
- 21 service restarts on 20 days and 12 resyncs on 11 days.
- Segments per day: 1 on 554 days, 2 on 26, 3 on 2 and 4 on 1.
- `hft ingest report` prints the per-day table.

## Gaps

`hft.data.gaps` computes, per day, the positions where `ts[i+1] - ts[i]` exceeds the gap threshold
from config. Consumers get a boolean mask. The ingest already counts these gaps per day with the same
idea (`ingest.gap_max_s`, 2 s). The largest normal step on the sample days is 0.8 s; over the full
period 218 steps exceed 2 s, and a Bybit service restart leaves about 3 s.

- A window or a label horizon that spans a gap, crosses a `segment` boundary, or contains a row
  with `valid = false`, is invalid and is excluded from every dataset.
- Midnight is never continuous: a hole of up to 3 s before the opening snapshot (see above), and
  `segment` restarts per day. **Open decision 6** (`implementation-plan.md`, recommended): confine
  windows and horizons to one UTC day. Crossing midnight would need stitching across the hole.
- No forward-fill or interpolation across gaps.

## Loader API (`hft.data.loader`)

```python
class LobLoader:
    def __init__(self, cfg: DataConfig) -> None: ...

    def days(self, split: Split, *, allow_test: bool = False) -> list[date]:
        """Days of a split from the split config. Raises on TEST unless allow_test."""

    def scan_book(self, start: datetime, end: datetime, depth: int) -> pl.LazyFrame:
        """Stored rows (one per Bybit message) in [start, end). Lazy. For deterministic models and analysis."""

    def bars(self, start: datetime, end: datetime, every: str) -> pl.LazyFrame:
        """Regular-grid view: last mid/bid/ask and book sizes per interval, as known at interval end."""

    def windows(self, split: Split, spec: WindowSpec, *, allow_test: bool = False) -> WindowDataset:
        """Torch Dataset over cached feature tensors (memmap). Builds the cache if missing."""
```

```python
@dataclass(frozen=True)
class DataSpec:            # declared by each model, filled from its config
    source: Literal["book", "bars"]
    depth: int
    window_ticks: int | None
    bar_every: str | None
    feature_set: str
```

**DECISION — traded volume.** The order book has resting sizes, not traded volume. "Price-volume per
second" bars need a trades feed as a second raw source, which `hft ingest` does not fetch. Ask the
user before implementing volume in `bars()`.

## Feature cache and `WindowDataset`

- `X.npy` float32 `[n_rows, n_features]`, `ts.npy` int64 ns, `mid.npy` float64 (raw mid),
  `y.npy` int8 in the separate `labels/` cache (`-1` = no valid label). Opened with `np.load(..., mmap_mode="r")`.
- The dataset holds an index of valid end positions `j`. Sample `j` returns
  `X[j-W+1 : j+1]` and `y[j]`. It never copies the full array.
- Valid `j`: the window and the label horizon contain no gap, no `segment` boundary and no row with
  `valid = false`, and `y[j] != -1`.
- `stride` subsamples the index, not the array.
- Size check before building: `rows x features x 4 bytes`, compared against free disk and the memory
  budget. The array stays a memmap; do not `.to(device)` the whole thing.

## Causal normalisation (`feature_set = "lob_zscore"`)

For day `D`, mean and std per column are computed from days `D-k … D-1` (`k` from config), never from
`D` itself. Days without `k` full prior days are warm-up: features are not
produced for them. Per-day sufficient statistics (count, sum, sum of squares) are cached so the rolling
window is a cheap merge.

## Labels (`hft.labels`)

- Input: raw `mid = (bid_0_price + ask_0_price) / 2` in Float64.
- Decision time is `ts[j]`. The future price is the mid of the first row with
  `ts >= ts[j] + horizon`, in the same day and the same `segment`, with no gap in between;
  otherwise the label is `-1`.
- Label rules are in `evaluation-protocol.md`; label values are config.

## Batch/online parity

`hft replay` feeds historical snapshots one by one through the online feature code and asserts the
output equals the batch feature cache. This is the serving path; a live feed can be attached to the
same interface later. **DECISION:** live websocket ingestion is out of scope until the user asks.

## Checklist for any change to data code

- [ ] No pandas/cuDF import; lazy scan; at most one day collected at a time
- [ ] `ts` is the only clock used
- [ ] New feature has a perturbation test in `tests/invariants/`
- [ ] Gaps respected (mask used, nothing filled)
- [ ] Cache key (`config_hash`) changes when behaviour changes
- [ ] This file updated if schema, layout or API changed
