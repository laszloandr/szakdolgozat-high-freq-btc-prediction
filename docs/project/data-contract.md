# Data contract

One loader serves every model. A model declares what it needs (`DataSpec`); it never opens a file.

## Storage layout (`run.data_root`, `~/hft-data` for real data)

```
lob/bybit-spot-BTCUSDT/YYYY-MM-DD.parquet       one file per UTC day; the immutable input
lob/bybit-spot-BTCUSDT/_manifest/YYYY-MM-DD.json per-day record: source, raw sha256, checks, status
cache/features/<key>/date=YYYY-MM-DD/{X.npy,ts.npy,mid.npy,block.npy,meta.json}
cache/features/<key>/stats/YYYY-MM-DD.json       per-day sufficient statistics
cache/labels/<key>/date=YYYY-MM-DD/{y.npy,meta.json}   separate cache: a label change does not rebuild features
runs/<run_id>/                                   one directory per run (pipeline or ingest)
scratch/                                         ad-hoc output from notebooks; never read by the pipeline
```

- `lob/` is written only by `hft ingest` (`data-download.md`). The raw archive files it is built
  from live in `ingest.raw_dir` (`~/data/lob-raw`) only until their day is verified, then they are
  deleted. The day files are therefore the input of record; rebuilding one needs a new download.
- Everything else is a cache that can be deleted and rebuilt.
- `<key>` is the runner's stage key (`src/hft/runner/cache.py`): a hash of the stage's config
  section (which includes the feature set), the upstream keys or input day identities, and the
  stage's source code. Changing any of them creates a new directory; nothing is overwritten.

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
amount of time in different parts of the period. Every consumer therefore works on the fixed time
grid below (decision 13, decided 2026-12-06).

## Time grid (`hft.features.grid`)

- Grid points at `midnight + n × grid_ms` (`grid_ms` = 200 from config), from the first grid point at
  or after the day's first `ts` to the last one at or before its last `ts`. At most 432,000 a day.
- The value at grid point `g` is the book after the **last row with `ts ≤ g`** (the last of rows with
  equal `ts`). That row was published by `g`, so a trader could have seen it at `g`; a row with
  `ts > g` would be information from the future.
- In the 100 ms period this keeps the state at every 200 ms point (about every second row; picked by
  time, not by position). In the 200 ms period an interval Bybit skipped because the book did not
  change repeats the last state, which is the true state.
- Grid points inside a gap get block −1 (see Gaps) and are never used.
- Optional interval aggregates (decision 17): for the interval `(g − grid_ms, g]`, the number of rows
  and the order flow imbalance summed over them, computed from the per-message rows. They keep
  information about the rows the end-of-interval state drops.

Example (100 ms period):

| row `ts` | …00.301 | …00.398 | …00.502 | …00.597 |
|---|---|---|---|---|
| value of grid point | — | …00.4 | — | …00.6 |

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

Continuity information lives in three places:

| What | Where | Meaning |
|---|---|---|
| `valid` | column of every row | false while the local book is not known to equal Bybit's |
| `segment` | column of every row | continuity segment; rows of different segments are not continuous |
| gap | not stored; derived from two neighbouring rows | `ts[i+1] - ts[i]` exceeds the gap threshold (2 s for windows and horizons, decision 7). A gap is a property between rows, so it cannot be a column of one row. |
| per-day counts | `_manifest/<day>.json` | invalid rows, segments, gaps and check results for the day |

`hft.data.gaps` combines them per day into a **block id** for every row: a break comes before row
`i+1` if the step to it exceeds the threshold, if `segment` changes, or if a row has `valid = false`;
a block is a stretch with no break. On the grid, a point takes its as-of row's block, or −1 if it
lies inside an over-threshold step or its as-of row is invalid. The ingest already counts gaps per
day with the same idea (`ingest.gap_max_s`, 2 s). Over the full period 218 steps exceed 2 s and
41,269 exceed 1 s; the latter are quiet intervals with an unchanged book, not outages.

- A window or a label horizon is valid only if all its grid points have the same block id (≥ 0).
  One that spans a gap, crosses a `segment` boundary or contains a row with `valid = false` is
  excluded from every dataset. Example: with a 20 s window and a 30 s horizon, a sample at 12:00:20
  needs one block from 12:00:00 to 12:00:50.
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
    window_steps: int | None   # grid steps; W = 100 is 20 s on the 200 ms grid
    bar_every: str | None
    feature_set: str           # lob_zscore | lob_relative
```

A feature set may have columns that are not book levels (`lob_relative`: mid return, imbalances,
interval aggregates). `meta.json` lists the level block and the other columns separately so a model
can route them differently (phase 6).

**DECISION — traded volume.** The order book has resting sizes, not traded volume. "Price-volume per
second" bars need a trades feed as a second raw source, which `hft ingest` does not fetch. Ask the
user before implementing volume in `bars()`.

## Feature cache and `WindowDataset`

- One row per grid point. `X.npy` float32 `[n_rows, n_features]`, `ts.npy` int64 ns (the grid
  point), `mid.npy` float64 (raw mid of the as-of row), `block.npy` int32 (−1 = unusable),
  `y.npy` int8 in the separate `labels/` cache (`-1` = no valid label). Opened with
  `np.load(..., mmap_mode="r")`. `meta.json` names every column in order.
- The dataset holds an index of valid end positions `j`. Sample `j` returns
  `X[j-W+1 : j+1]`, `y[j]` and `ts[j]` (the decision time). It never copies the full array.
- Valid `j`: `block[j-W+1 … j]` is one block ≥ 0, and `y[j] != -1` (which already implies the
  horizon stays in that block).
- `stride` subsamples the index, not the array: every grid point still appears in the input of up to
  `W` windows; the stride only decides which points become decision points. With decision 19, train
  uses a new seeded offset per epoch and val, test and the backtest use every valid point.
- Size check before building: `rows x features x 4 bytes`, compared against free disk and the memory
  budget. The array stays a memmap; do not `.to(device)` the whole thing.

## Feature sets

The feature set is part of the feature config, so each set has its own cache.

| Set | Columns (per grid point) | Status |
|---|---|---|
| `lob_zscore` | `4 × depth` in the per-level layout `[ask_p, ask_s, bid_p, bid_s]` (decision 8): raw prices and sizes | planned (the DeepLOB paper's input) |
| `lob_relative` | the same level layout with each price as `(price − mid) / tick` and each size as `log1p(size)`; plus the mid's log return per grid step, level-1 imbalance `(bid_0_size − ask_0_size) / (bid_0_size + ask_0_size)`, the same imbalance summed over the levels, and the interval aggregates if decision 17 is accepted | proposed (decision 16) |

Why `lob_relative`: z-scoring raw prices hides the book's shape. With BTC at 60,000 $, a 5-day mean of
61,000 $ and a σ of 2,000 $, every price is about −0.5 and one tick (0.1 $) is about 0.00005, so the
levels' distances and the spread are invisible next to the price level. Distances in ticks and
log sizes are stable from day to day and show that shape directly.

Every column of every set is causal: its value at grid point `g` uses only rows with `ts ≤ g`.

## Causal normalisation (every feature set)

- For day `D`, the mean and std are computed from the grid points of days `D-k … D-1` (`k` = 5,
  decision 7), never from `D` itself. They are fixed for the whole of day `D` and move forward one
  day at a time.
- Every column is scaled, prices and sizes alike: `(x − mean) / max(std, sigma_floor)`.
- Statistics per column or per kind (all prices, all sizes): `norm_scope`, decision 14.
  `sigma_floor`: decision 15.
- Days without `k` prior days are warm-up: they provide statistics, never features.
- Per-day sufficient statistics (count, mean, M2) are cached and merged with the pairwise (Chan)
  formula, which stays exact for prices near 10⁵.

## Labels (`hft.labels`)

- Input: raw `mid = (bid_0_price + ask_0_price) / 2` in Float64, from `mid.npy` (the as-of row of each
  grid point), never from `X`.
- Decision time is the grid point `t`. The future price is the mid at grid point `t + horizon`, which
  must be in the same block as `t`; otherwise the label is `-1`.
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
- [ ] Cache key (the runner's stage key) changes when behaviour changes
- [ ] This file updated if schema, layout or API changed
