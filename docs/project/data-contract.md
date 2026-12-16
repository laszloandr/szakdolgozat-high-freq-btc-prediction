# Data contract

One loader serves every model. A model declares what it needs (`DataSpec`); it never opens a file.

## Storage layout (`run.data_root`, `~/hft-data` for real data)

```
lob/bybit-spot-BTCUSDT/YYYY-MM-DD.parquet       one file per UTC day; the immutable input
lob/bybit-spot-BTCUSDT/_manifest/YYYY-MM-DD.json per-day record: source, raw sha256, checks, status
cache/features/<key>/meta.json, _stage.json
cache/features/<key>/date=YYYY-MM-DD/{ts,block,price,size,net_ofi,absolute_ofi_sum,net_ofi_deep,update_count,book_age_ms}.npy
cache/features/<key>/stats/YYYY-MM-DD.json       per-day sufficient statistics, every representation
cache/features/<key>/diag/YYYY-MM-DD.json        per-day descriptive diagnostics
cache/feature_report/<key>/report.{json,md}      σ and regime evidence, train days only
cache/label_report/<key>/report.{json,md}        horizon and threshold evidence, train days only
cache/labels/<key>/meta.json; date=YYYY-MM-DD/y.npy   separate cache: a label change does not rebuild features
runs/<run_id>/                                   one directory per run (pipeline or ingest)
scratch/                                         ad-hoc output from notebooks; never read by the pipeline
```

- `lob/` is written only by `hft ingest` (`data-download.md`). The raw archive files it is built
  from live in `ingest.raw_dir` (`~/data/lob-raw`) only until their day is verified, then they are
  deleted. The day files are therefore the input of record; rebuilding one needs a new download.
- Everything else is a cache that can be deleted and rebuilt.
- `<key>` is the runner's stage key (`src/hft/runner/cache.py`): a hash of the stage's config
  sections, the upstream keys or input day identities, and the stage's source code. Changing any of
  them creates a new directory; nothing is overwritten.
- A day's input identity is its raw sha256, Parquet size and converting run, all from the manifest.
  It is part of the `features` key, and it is written to the run's `manifest.json` (`inputs`) and to
  the output's `_stage.json`.
- The feature cache holds the **representation-independent, un-normalised** grid (decision 23,
  2026-12-08; ADR 0002 A9). The price and volume representation, the derived auxiliary columns and
  the z-score are applied when samples are read. There is no normalised cache per experiment; one
  would cost about 40 GB per variant (187 GB free on 2026-12-06).

## Source

Bybit spot BTCUSDT, from Bybit's public historical archive: one zip of JSON-lines messages per UTC
day, a 200-level book as a snapshot followed by deltas. Observed format, cadence and day boundaries:
`bybit-format-notes.md`. The earlier Binance data from lakeapi is gone and not comparable.

**New work uses Bybit's linear perpetual** (ADR 0009, 2026-12-16): the same archive, format and schema,
stored in `lob/bybit-linear-BTCUSDT/`. What differs: the archive holds 500 levels per side before
2025-08-21 and 200 from then on; the push grid is 100 ms on every day checked, with no switch; the
model's grid is 1,000 ms. The numbers below were measured on spot.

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
- Grid point `g` summarises the interval `(g − grid_ms, g]` with the aggregates below, so that
  information from the messages the end-of-interval state drops is kept.
- Edge rule (decision 22, 2026-12-08): a grid point is usable only if the previous grid point is in
  the same block; the first grid point of every block gets −1. The rule does not depend on the
  feature configuration, so every experiment sees the same samples.

Example (100 ms period):

| row `ts` | …00.301 | …00.398 | …00.502 | …00.597 |
|---|---|---|---|---|
| value of grid point | — | …00.4 | — | …00.6 |

## Per-message OFI and interval aggregates (`hft.features.events`)

Computed on the stored per-message rows **before** resampling, within one block only (ADR 0002 B1).
A Bybit message may aggregate several underlying events, so "per message" is the finest level
available, not per event.

Order flow imbalance between consecutive messages `n−1 → n` of the same block (Cont, Kukanov and
Stoikov 2014), with `P, q` the best price and size of each side:

```
e_bid = +q_bid[n]                    if P_bid[n] >  P_bid[n-1]
        q_bid[n] - q_bid[n-1]        if P_bid[n] == P_bid[n-1]
        -q_bid[n-1]                  if P_bid[n] <  P_bid[n-1]
e_ask = +q_ask[n-1]                  if P_ask[n] >  P_ask[n-1]
        -(q_ask[n] - q_ask[n-1])     if P_ask[n] == P_ask[n-1]
        -q_ask[n]                    if P_ask[n] <  P_ask[n-1]
OFI[n] = e_bid + e_ask               (BTC; positive = buying pressure)
```

Example: the best bid moves from 60,000.0 to 60,000.1 $ and its size from 5 to 3 BTC. `e_bid` is +3,
not −2, because the 3 BTC are a new, higher level. The first message of a block has no OFI.

OFI measures changes in displayed liquidity from placements, cancellations and executions together;
it is not traded flow, which this archive does not contain.

**Deep OFI** (decision 26, ADR 0002 A19). The same rules applied to each level `k = 1 … depth−1`
(the best level excluded), with `P, q` the price and size of rank `k` of each side, summed without
weights:

```
OFI_deep[n] = Σ_{k=1..depth−1} (e_bid,k[n] + e_ask,k[n])
```

Levels are ranks (Xu, Gould and Howison 2019). When a best price moves, every deeper rank shifts and
compares two different price levels; for example, when the best bid is taken out, the bid side adds
`−Σ_{k≥1} q_bid,k[n−1]`. A new level inside the top `depth` pushes the old last rank out of view,
which counts as a removal. `OFI_deep` is undefined exactly where `OFI` is.

Per grid interval `(g − grid_ms, g]`, using the messages of `g`'s block only:

| Column | Definition |
|---|---|
| `net_ofi` | sum of `OFI[n]` |
| `absolute_ofi_sum` | sum of `abs(OFI[n])` |
| `net_ofi_deep` | sum of `OFI_deep[n]` (decision 26) |
| `update_count` | number of messages, including those that change only levels below the top 10 (22–23 % of messages on the measured days). Observed publication activity, not the number of market events (decision 2026-12-08). |
| `book_age_ms` | `g` minus the `ts` of the as-of message |

`update_count` and `book_age_ms` are diagnostics only, never model inputs (ADR 0002 A16). They encode the
publication regime.

- Inside a block, an interval with no message is an observation. Bybit skips an interval only when
  the book did not change, so the count is 0, the OFI sums are 0 and the age grows.
- A grid point outside a block, or the first of a block (decision 22), has block −1. Its aggregates
  are never used and never stand in as zeros (stored as NaN for the OFI columns and −1 for
  `update_count` and `book_age_ms`).
- Comparability across the 2026-03-19 publication switch (about 1 message per interval before it,
  about 2 after) was measured on train days. Only `update_count` and `book_age_ms` shift, and
  both are diagnostics only (decision 21, ADR 0002 A16–A17). `net_ofi_deep`, added later, shows
  no shift either (checked 2026-12-12, ADR 0002 A17).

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

Continuity information lives in four places:

| What | Where | Meaning |
|---|---|---|
| `valid` | column of every row | false while the local book is not known to equal Bybit's |
| `segment` | column of every row | continuity segment; rows of different segments are not continuous |
| gap | not stored; derived from two neighbouring rows | `ts[i+1] - ts[i]` exceeds the gap threshold (2 s for windows and horizons, decision 7). A gap is a property between rows, so it cannot be a column of one row. |
| per-day counts | `_manifest/<day>.json` | invalid rows, segments, gaps and check results for the day |

`hft.data.gaps` combines them per day into a **block id** for every row: a break comes before row
`i+1` if the step to it exceeds the threshold, if `segment` changes, or if a row has `valid = false`;
a block is a stretch with no break. On the grid, a point takes its as-of row's block, or −1 if it
lies inside an over-threshold step or its as-of row is invalid. Whether a point lies inside such a
step depends on when the next row arrives, which is after the point. This affects only which points
are usable, never a value. It is conservative: any label from such a point would cross the gap and
be invalid anyway. The ingest already counts gaps per
day with the same idea (`ingest.gap_max_s`, 2 s). Over the full period 218 steps exceed 2 s and
41,269 exceed 1 s; the latter are quiet intervals with an unchanged book, not outages.

- A window or a label horizon is valid only if all its grid points have the same block id (≥ 0).
  One that spans a gap, crosses a `segment` boundary or contains a row with `valid = false` is
  excluded from every dataset. Example: with a 20 s window and a 30 s horizon, a sample at 12:00:20
  needs one block from 12:00:00 to 12:00:50.
- Midnight is never continuous: a hole of up to 3 s before the opening snapshot (see above), and
  `segment` restarts per day. Windows and horizons stay inside one UTC day (decision 6, decided
  2026-12-08).
- No forward-fill or interpolation across gaps.

## Dataset API (built in phase 5; ADR 0005)

There is no separate loader class. The days of a split come from `hft.datasets.splits.days` (the
test guard), and the windowed dataset reads the caches that the `features` and `labels` stages
built; it never builds a cache itself. `bars()` and a trades source stay deferred (ADR 0004 A8).

```python
class WindowDataset:                      # hft.datasets.windows
    def __init__(self, cfg: Config, split: Split, *, feature_dir: Path, label_dir: Path,
                 spec: DatasetConfig | None = None, allow_test: bool = False) -> None: ...
    days: list[date]                      # the split's days; TEST raises unless allow_test
    floor_bound: dict[str, list[str]]     # day -> auxiliary columns whose σ floor binds
    def __len__(self) -> int: ...         # number of valid decision points
    def eval_points(self) -> Points: ...  # every valid point, time order (val, test, backtest)
    def train_points(self, epoch: int, *, shuffle: bool = True) -> Points: ...  # bench-data only
    def train_chunks(self, epoch: int) -> list[TrainChunk]: ...  # the training order (ADR 0005 A8)
    def load_chunk(self, days: np.ndarray, *, pool: Executor | None = None) -> ChunkData: ...
                                          # a chunk's days in RAM, every row normalised once (A10)
    def files(self, k: int) -> dict[str, Path]: ...               # the files day k reads
    def read(self, day: np.ndarray, row: np.ndarray, data: ChunkData | None = None) -> Batch: ...
                                          # memmaps: per window (reference); chunk: a gather, bitwise equal

@dataclass(frozen=True)
class ChunkData:        # read-only, shared by the threads; day days[i] holds rows start[i] … start[i+1]-1
    days: np.ndarray    # int64, sorted day indices
    start: np.ndarray   # int64 [len(days) + 1]
    level: np.ndarray   # float32 [rows, 4·depth], normalised
    aux: np.ndarray     # float32 [rows, K], normalised
    y: np.ndarray       # the label cache's dtype [rows]
    ts: np.ndarray      # int64 [rows]
    valid: np.ndarray   # bool [rows]: the sampler's valid points (D3); the one window-dependent field

@dataclass(frozen=True)
class TrainChunk:
    days: np.ndarray    # sorted day indices; ceil(n / train_chunk_days) even chunks per epoch
    day_idx: np.ndarray # int32 [samples], shuffled within the chunk from (seed, epoch, chunk)
    rows: np.ndarray    # int64 [samples]

def produce(ds, chunks, batch_size, *, threads, queue_depth, stats=None) -> Iterator[Batch]: ...
                                          # hft.datasets.producer: batches on threads, in order (A9)

@dataclass(frozen=True)
class Batch:
    level: np.ndarray   # float32 [B, W, 4·depth], decision-8 layout
    aux: np.ndarray     # float32 [B, W, K], the configured auxiliary columns in schema order
    y: np.ndarray       # int64 [B]: DOWN 0, FLAT 1, UP 2
    ts: np.ndarray      # int64 [B]: the decision time ts[j], ns UTC (D14)
    day: np.ndarray     # int32 [B]: index into days
```

The input configuration comes from the `dataset` config section: `window`, `train_stride`,
`train_chunk_days`,
`price`, `volume`, `aux` and `sigma_floor` (ADR 0005 A5); `threads` and `queue_depth` are
`produce`'s batch preparation (decision 32, ADR 0005 A9: 4 and 8). Phase 6 fills the model's `DataSpec`
from it:

```python
@dataclass(frozen=True)
class DataSpec:            # declared by each model (phase 6)
    depth: int
    window_steps: int          # rows of a window
    row_step: int              # grid steps between two rows; 1 = every 200 ms (ADR 0006 A2)
    history_rows: int          # consecutive rows required up to a decision point (ADR 0006 A2)
    price: str                 # raw | ticks | bps          (ADR 0002 B5)
    volume: str                # raw | log1p                (ADR 0002 B6)
    aux: tuple[str, ...]       # subset of the auxiliary columns, in schema order; () = original DeepLOB
```

A sample has a level block (`W × 4·depth`) and, if `aux` is not empty, an auxiliary block (`W × K`).
`Batch` returns them separately so the model routes them differently (phase 6).

`row_step` above 1 takes snapshots, not averages, and refuses auxiliary columns. `history_rows`
longer than the window's span gives different windows the same decision points. A model's `DataSpec`
is saved with it and compared with the dataset before it predicts (`hft.models.base`).
`WindowDataset(labelled=False)` also serves points without a label, for evaluation only (`y` = −1,
D20). `state(points)` gives the raw past-only quantities the baselines read, `outcome(points)` the
realised change, for evaluation only.

**Stored predictions** (`hft.eval.predictions`): Parquet, one row per decision point in time order:
`ts`, `day`, `block`, `y`, `mid2`, `change` (half-ticks), `logit_*` and `p_*` for down, flat and up.
The forecast carries the times of its batches, and they must equal those of the points (D14).

**DECISION — traded volume.** The order book has resting sizes, not traded volume. "Price-volume per
second" bars need a trades feed as a second raw source, which `hft ingest` does not fetch. Ask the
user before implementing volume in `bars()`.

## Feature cache and `WindowDataset`

Decision 23 (2026-12-08). One directory per day, `.npy` files read as memmaps. **Every grid point**
from the first grid point at or after the day's first `ts` to the last one at or before its last
`ts` is stored, including points in gaps (block −1). Index `j` therefore always means
`first + j × grid_ms`, and a horizon `H` is `H / grid_ms` index steps.

| File | Type, shape | Content |
|---|---|---|
| `ts.npy` | int64 `[n]` | the grid point, ns UTC |
| `block.npy` | int32 `[n]` | block id; −1 = unusable (gap, invalid row, first point of a block) |
| `price.npy` | int32 `[n, 2·depth]` | `ask_{i}_price`, `bid_{i}_price` as integer ticks of the as-of row; exact (at most about 1.3 million) |
| `size.npy` | float32 `[n, 2·depth]` | `ask_{i}_size`, `bid_{i}_size` of the as-of row, BTC |
| `net_ofi.npy`, `absolute_ofi_sum.npy`, `net_ofi_deep.npy` | float32 `[n]` | interval aggregates (see above), from float64 per-message OFI |
| `update_count.npy`, `book_age_ms.npy` | int32 `[n]` | interval aggregates |

- 47 columns, about 192 bytes per point: about 83 MB a day and 48 GB for the 583 days. A size check
  against free disk runs before building.
- `meta.json` holds the schema version (2), the cache columns, the `price` and `size` column names in
  order, the auxiliary column order, the tick and ticks per unit, `grid_ms`, `depth`, the gap
  threshold (`gap_max_ms`) and the list of days.
- Nothing in the cache is normalised or representation-specific.
- **Not stored; computed when read**, by one pure function in `hft.features.represent`:
  - mid = `(ask_0 + bid_0) × tick / 2` from the level-0 ticks. It is exact, in half-ticks, and is the
    same value as the raw `(bid_0_price + ask_0_price) / 2`;
  - `mid_return`, `obi_l1`, `obi_l10`;
  - every price and volume representation.
- Sizes are float32: about 7 significant digits. Above about 10 BTC the 6th decimal is not exact,
  which is below the precision of the float32 model.

The labels are `y.npy` int8 in the separate `labels/` cache, where `-1` means no valid label.

- The dataset holds an index of valid end positions `j`. Sample `j` reads rows `j-W … j`: the window
  `j-W+1 … j` plus one row before it, which `mid_return` needs. The edge rule guarantees that this row
  is in the same block. The dataset then applies the configured representation, computes the
  selected derived columns, applies the z-score of that day's statistics, and returns the level
  block, the auxiliary block, `y[j]` and `ts[j]` (the decision time). It never copies the full array.
- The representation code is one pure function in `hft.features`, used both by the statistics stage
  and by the dataset. A test checks that the dataset's output equals a directly computed normalised
  array on a synthetic day.
- Valid `j`: `block[j-W+1 … j]` is one block ≥ 0, and `y[j] != -1` (which already implies the
  horizon stays in that block). A window lies inside one UTC day (decision 6), so one day's statistics
  apply to the whole sample.
- `stride` subsamples the index, not the array: every grid point still appears in the input of up to
  `W` windows; the stride only decides which points become decision points. With decision 19, train
  uses a per-epoch offset on the grid position since midnight, a seeded permutation per cycle of
  `stride` epochs (ADR 0005 A2), and val, test and the backtest use every valid point.
- Evaluation reads the memmaps in time order; the whole array is never moved to the device. The
  train days (about 37 GB) exceed the 24 GB of memory, and a global shuffle over them was
  disk-bound (`hft bench-data`, ADR 0005 Measured). Training therefore reads a seeded permutation of
  the train days in chunks of at most `train_chunk_days` (64) days, each read into RAM before use
  (`load_chunk`, past the page cache) and shuffled within (ADR 0005 A8, measured by
  `hft bench-chunks`). The load computes every row's model input once, with the same function as
  the memmap path and independent of the window and the sampling, so a batch only gathers its
  windows (ADR 0005 A10; a row lies in about `W` / stride windows of an epoch). Batches are prepared on a thread pool sharing the chunk and handed out in
  order (`hft.datasets.producer`, ADR 0005 A9, measured by `hft bench-threads`). Training time per
  run is measured in phase 6 before E0 (ADR 0002 A20).
- Building a dataset checks that the label cache belongs to the feature cache (`_stage.json`), has
  the same grid and, per day, the same number of points and first `ts`; it refuses the warm-up
  split, a zero level σ and a non-finite auxiliary σ (ADR 0005 B4, A10). A non-finite value inside
  a valid window fails when its chunk is loaded or its batch read from the memmaps.

## Input representation

A configuration is the triple `(price, volume, aux)` (ADR 0002). E0 = (`raw`, `raw`, none) is the
DeepLOB paper's input when `W` = 100; with `W` = 1500 it is the paper's network on a longer window
(ADR 0002 A20). The level block always has the decision-8 layout `[ask_p, ask_s, bid_p,
bid_s]` × levels; only the meaning of its values changes.

| `price` | Value per price column | Note |
|---|---|---|
| `raw` | price | the paper's input; reference |
| `ticks` | `(price − mid) / tick` | `tick` = 0.1 $, constant on all 583 days (every price a multiple of 0.1, smallest level step 0.1 on every day; measured 2026-12-07). The stage asserts the grid. |
| `bps` | `(price / mid − 1) × 10⁴` | mid ranges 41,863–126,193 $ over the period, so one tick is 0.008–0.024 bps |

| `volume` | Value per size column |
|---|---|
| `raw` | size in BTC |
| `log1p` | `log(1 + size)` |

Auxiliary columns, schema order:

| Column | Definition |
|---|---|
| `mid_return` | `mid[j] / mid[j−1] − 1` between neighbouring grid points of one block, from Float64 mid |
| `obi_l1` | `(bid_0_size − ask_0_size) / (bid_0_size + ask_0_size)`, raw sizes |
| `obi_l10` | the same with sizes summed over levels 0 … depth−1 |
| `net_ofi`, `absolute_ofi_sum`, `net_ofi_deep` | see "Per-message OFI and interval aggregates" |

The model's auxiliary columns are these six. `update_count` and `book_age_ms` are stored and have
statistics for the feature report, but are never model inputs (ADR 0002 A16).

- `mid` is the raw `(bid_0_price + ask_0_price) / 2` of the as-of row, computed from the level-0
  ticks, the same as for the labels.
- Absolute USD distance (`price − mid`) is not an option: with a constant tick it equals
  `0.1 × ticks`, and the z-score makes the two identical.
- Representations are never combined in one tensor (ADR 0002, Rejected).
- Every column is causal: its value at grid point `g` uses only rows with `ts ≤ g`.

## Causal normalisation (every representation)

- For day `D`, the mean and std are computed from the grid points of days `D-k … D-1` (`k` = 5,
  decision 7), never from `D` itself, on the values **after** the representation. They are fixed for
  the whole of day `D` and move forward one day at a time.
- Every column is scaled: `(x − mean) / std`.
- Level block: statistics per kind (decision 14): one mean/std over all price columns, one over all
  size columns. Auxiliary columns: one pair per column.
- Zero or near-zero std (decision 15, 2026-12-08):
  - the level block fails the stage on σ = 0 or a non-finite σ;
  - an auxiliary column is scaled by `max(std, sigma_floor[col])`, with a per-column floor in its own
    unit. The floors are applied when samples are read (phase 5, `hft.features.normalize.zscore`);
    each day on which a floor binds is recorded in that run's record;
  - the floor values are chosen from train days only.
- Days without `k` prior days are warm-up: they provide statistics, never samples.
- Per-day sufficient statistics (count, mean, M2) over the day's usable grid points are computed in
  one pass for every representation:
  - price `raw`, `ticks` and `bps`, each pooled over its 20 columns;
  - size `raw` and `log1p`, each pooled over its 20 columns;
  - each auxiliary column, the derived ones included.

  They are cached as one small file per day and merged with the pairwise (Chan) formula, which stays
  exact for prices near 10⁵.
- These are causal online statistics: day D uses only the inputs of days before D, as a live system
  would. They are not fitted on a split, so they run on every day, val and test included
  (`.claude/rules/data-separation.md`).
- The days 2026-03-19 … 03-23 are normalised with statistics that span the publication switch.
  For the model's inputs this needs no special handling (decision 21, ADR 0002 A17).

## Labels (`hft.labels`)

- Input: raw `mid = (bid_0_price + ask_0_price) / 2` in Float64, computed from the level-0 ticks of the
  feature cache (the as-of row of each grid point). Never from a representation or a normalised
  value.
- Decision time is the grid point `t`. The future price is the mid at grid point `t + horizon`, which
  must be in the same block as `t`; otherwise the label is `-1`.
- Label rules are in `evaluation-protocol.md`; label values are config.
- Computed exactly in integers: `mid2 = ask_0 + bid_0` in ticks (twice the mid), `d = mid2[t+h] −
  mid2[t]`; `r > θ` is `d · 10⁴ > θ_bps · mid2[t]`. The label function refuses float input (ADR 0003
  C7).
- `t + h` must lie in the same continuous run of one block id as `t`, inside the day; otherwise −1.
- Stored by the `labels` stage (ADR 0003 C4): `cache/labels/<key>/date=D/y.npy`, int8 per grid
  point, DOWN 0, FLAT 1, UP 2, no label −1; one `meta.json` holds the horizon (seconds and steps),
  the threshold, the encoding and per day the number of points and the first `ts` (phase 5 checks
  both against the feature cache, D14), plus the class counts except on test days (D4). Labels
  exist for every day; val and test labels are never read for a modelling decision (C2).

## Batch/online parity

Deferred (`implementation-plan.md` §2.3): `hft replay`, which would check batch/online parity, is
built only if a live feed is decided on. Live websocket ingestion is out of scope until the user
asks.

## Checklist for any change to data code

- [ ] No pandas/cuDF import; lazy scan; at most one day collected at a time
- [ ] `ts` is the only clock used
- [ ] New feature has a perturbation test in `tests/test_causality.py`
- [ ] OFI and aggregates: price-level changes, empty intervals and block boundaries tested
- [ ] Gaps respected (mask used, nothing filled)
- [ ] Cache key (the runner's stage key) changes when behaviour changes
- [ ] This file updated if schema, layout or API changed
