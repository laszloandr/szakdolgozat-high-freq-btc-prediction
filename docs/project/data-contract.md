# Data contract

One loader serves every model. A model declares what it needs (`DataSpec`); it never opens a file.

## Storage layout (`$HFT_DATA_ROOT`)

```
raw/book/exchange=BINANCE/symbol=BTC-USDT/date=YYYY-MM-DD/data.parquet   immutable, zstd
raw/_manifest.parquet                    one row per (table, date): rows, first/last ts, max gap, sha256
features/<feature_set>/<config_hash>/date=YYYY-MM-DD/{X.npy,ts.npy,mid.npy,meta.json}
labels/<config_hash>/date=YYYY-MM-DD/{y.npy,meta.json}   separate cache: a label change does not rebuild features
runs/<run_id>/                           one directory per pipeline run (implementation-plan.md §3)
scratch/                                 ad-hoc output from notebooks; never read by the pipeline
mlflow.db, mlartifacts/
```

- One file per UTC day. A day file is sorted by `received_time` and has no duplicate rows.
- `raw/` is written only by `hft ingest`. Everything else is a cache that can be deleted and rebuilt.
- `config_hash` = hash of the resolved feature config (for `features/`) or label config plus the
  feature cache key (for `labels/`). Changing a parameter creates a new directory; nothing is
  overwritten.

## Raw `book` schema

| Column | Type | Notes |
|---|---|---|
| `received_time` | Datetime(ns, UTC) | **The clock.** Strictly non-decreasing within a day. |
| `origin_time` | Datetime(ns, UTC) | Exchange time. Unreliable (epoch-zero values seen). Informational only. |
| `bid_{i}_price`, `ask_{i}_price` | Float64 | `i` = 0..19, level 0 is best. |
| `bid_{i}_size`, `ask_{i}_size` | Float64 | Base-asset quantity at that level. |

Other columns delivered by lakeapi (for example sequence number, symbol, exchange) are kept as-is.
On the first real download, print the actual schema and update this table. Do not guess.

Observed in the old data (saved notebook outputs at `490027e`, two different samples):
- Normalised 2024-10-15 → 10-31 data: about 6.3 snapshots/s, largest gap 10.3 s.
- 2025-03-05 → 03-10 predictions file: inter-arrival 0.041–6.17 s, mean 0.155 s.

Sampling is **irregular**. "100 ticks" is not a fixed amount of time.

## Gaps

`hft.data.gaps` computes, per day, the positions where `received_time[i+1] - received_time[i]`
exceeds the gap threshold from config. Consumers get a boolean mask.

- A window or a label horizon that spans a gap is invalid and is excluded from every dataset.
- Day boundaries are not gaps by themselves; a window may cross midnight if the data is continuous.
  **Open decision 6** (`implementation-plan.md`): confine windows and horizons to one UTC day instead.
- No forward-fill or interpolation across gaps.

## Loader API (`hft.data.loader`)

```python
class LobLoader:
    def __init__(self, cfg: DataConfig) -> None: ...

    def days(self, split: Split, *, allow_test: bool = False) -> list[date]:
        """Days of a split from the split config. Raises on TEST unless allow_test."""

    def scan_book(self, start: datetime, end: datetime, depth: int) -> pl.LazyFrame:
        """Raw snapshots in [start, end). Lazy. For deterministic models and analysis."""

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

**DECISION — traded volume.** The `book` table has resting sizes, not traded volume. "Price-volume per
second" bars need the lakeapi `trades` table as a second raw source. Ask the user whether to ingest
`trades` before implementing volume in `bars()`.

## Feature cache and `WindowDataset`

- `X.npy` float32 `[n_rows, n_features]`, `ts.npy` int64 ns, `mid.npy` float64 (raw mid),
  `y.npy` int8 in the separate `labels/` cache (`-1` = no valid label). Opened with `np.load(..., mmap_mode="r")`.
- The dataset holds an index of valid end positions `j`. Sample `j` returns
  `X[j-W+1 : j+1]` and `y[j]`. It never copies the full array.
- Valid `j`: the window and the label horizon contain no gap, and `y[j] != -1`.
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
- Decision time is `ts[j]`. The future price is the mid of the first snapshot with
  `received_time >= ts[j] + horizon`.
- Label rules are in `evaluation-protocol.md`; label values are config.

## Batch/online parity

`hft replay` feeds historical snapshots one by one through the online feature code and asserts the
output equals the batch feature cache. This is the serving path; a live feed can be attached to the
same interface later. **DECISION:** live websocket ingestion is out of scope until the user asks.

## Checklist for any change to data code

- [ ] No pandas/cuDF import; lazy scan; at most one day collected at a time
- [ ] `received_time` is the only clock used
- [ ] New feature has a perturbation test in `tests/invariants/`
- [ ] Gaps respected (mask used, nothing filled)
- [ ] Cache key (`config_hash`) changes when behaviour changes
- [ ] This file updated if schema, layout or API changed
