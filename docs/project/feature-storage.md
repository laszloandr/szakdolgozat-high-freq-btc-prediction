# Feature storage and the data pipeline: verified description

This is the corrected version of the developer's working hypothesis about decision 23 (feature
storage), written in the same structure. It describes the state as built and decided on 2026-12-12
(phase 3, PR #4; deep OFI and phase 4, PR #6; ADR 0002 A1–A21, ADR 0003).

Markers:
- **[built]**: in the code and verified on real data;
- **[decided]**: fixed by the developer, not yet built;
- **[planned]**: a later phase.

## 1. What is persisted today

### 1.1 The order book store [built, phase 2]

One Parquet file per UTC day:
- path: `~/hft-data/lob/bybit-spot-BTCUSDT/YYYY-MM-DD.parquet`;
- size: 583 files from 2025-05-01 to 2026-12-04, 22.3 GB, zstd;
- **one row per Bybit message**, with the top 10 levels per side after the message was applied, so
  sampling in time is irregular;
- a per-day manifest next to each file (`_manifest/YYYY-MM-DD.json`): raw sha256, checks, conversion
  run.

| Column | Type | Meaning |
|---|---|---|
| `ts` | timestamp[ms, UTC] | Bybit push time: the only clock |
| `cts` | timestamp[ms, UTC] | matching-engine time; informational only |
| `u`, `seq` | int64 | update id and cross sequence |
| `valid` | bool | false while the rebuilt book is not known to equal Bybit's |
| `segment` | int32 | continuity segment within the day |
| `bid_{i}_price`, `bid_{i}_size`, `ask_{i}_price`, `ask_{i}_size` | float64 | `i` = 0…9, level 0 is the best |

Total: 46 columns.
- Names follow the pattern `bid_0_price`, not `bid_price_0`.
- About 22 % of the rows leave the top 10 unchanged, because the message changed deeper levels.
  "One row per reconstructed state" is therefore not quite right: it is one row per message.

### 1.2 The feature cache [built, phase 3]

One representation-independent, **un-normalised** dataset on a fixed 200 ms grid, stored as `.npy`
files and read as memmaps (not Parquet). Path:
`~/hft-data/cache/features/<key>/date=YYYY-MM-DD/<column>.npy`, where `<key>` is the runner's cache
key: config, input day identities and code. The current cache: key `c47f27…`, run
`20261212T120755Z-0554c0`, schema version 2.

Every grid point of the day is stored, from the first one at or after the day's first message to the
last one at or before its last message, **including points inside gaps**. Index `j` therefore always
means `first + j × 200 ms`. A day has at most 432,000 points.

| File | Type, shape | Columns | Role |
|---|---|---|---|
| `ts.npy` | int64 `[n]` | 1 | the grid point time, ns UTC |
| `block.npy` | int32 `[n]` | 1 | block id; −1 = unusable (gap, invalid row, first point of a block) |
| `price.npy` | int32 `[n, 20]` | 20 | prices as **integer ticks** (exact), order `ask_0, bid_0, ask_1, bid_1, …` |
| `size.npy` | float32 `[n, 20]` | 20 | sizes in BTC, same order |
| `net_ofi.npy` | float32 `[n]` | 1 | model input candidate |
| `absolute_ofi_sum.npy` | float32 `[n]` | 1 | model input candidate |
| `net_ofi_deep.npy` | float32 `[n]` | 1 | model input candidate: OFI of levels 1–9, summed (decision 26, ADR 0002 A19) |
| `update_count.npy` | int32 `[n]` | 1 | **diagnostic only** (decision 21, ADR 0002 A16) |
| `book_age_ms.npy` | int32 `[n]` | 1 | **diagnostic only** (decision 21, ADR 0002 A16) |
| **total** | | **47** | about 192 bytes per point, 83 MB a day, 45 GiB in all |

Next to the day directories:
- `meta.json`: column names and order, tick, grid, depth, gap threshold, schema version;
- `stats/YYYY-MM-DD.json`: per-day sufficient statistics (count, mean, M2) over the day's usable
  points, for every representation (section 3);
- `diag/YYYY-MM-DD.json`: descriptive per-day diagnostics (rows, gaps, blocks, message rate, usable
  share, quantiles of the five interval aggregates and of `top10_changes`, and `deep_ofi_sums`, the
  sums behind the `net_ofi_deep` evidence of ADR 0002 C3). `top_moves`, the number of messages that
  moved a best price, is a grid diagnostic that only feeds these sums; it is not stored.

A second stage, `feature_report`, writes `report.json` and `report.md`:
- a descriptive part over the full period;
- a modelling part from warm-up and train days only, which fails if it reads a later day. It also
  holds the `net_ofi_deep` evidence (correlation with `net_ofi`, re-indexing share; ADR 0002 C3).

`hft run` runs `features → feature_report → label_report → labels`; the two label stages are in 1.3.

### 1.3 The label cache and the label evidence [built, phase 4]

- `label_report`: the evidence for the horizon and the threshold, from train days only (it fails on
  a later day): `~/hft-data/cache/label_report/<key>/report.json` and `report.md`.
- `labels`: one int8 array per day, aligned row by row with the feature cache:
  `~/hft-data/cache/labels/<key>/date=YYYY-MM-DD/y.npy` (DOWN 0, FLAT 1, UP 2, no label −1), and one
  `meta.json` (horizon 600 s, 3,000 steps, threshold 20 bps, grid, encoding; per day the number of
  points, the first `ts` and, except for test days, the class counts). 583 days, about 242 MB.
- Built for every day, val and test included: a deterministic function of the raw mid, not a fit
  (ADR 0003 C2).

### 1.4 Corrections to the 50-column hypothesis

| Hypothesis | Verified state | Why |
|---|---|---|
| daily Parquet | `.npy` memmaps | Training reads random windows from about 450 days (37 GB) with 24 GB of memory. A memmap reads only the touched pages; Parquet would decompress whole row groups. Since ADR 0005 A8 training reads chunks of 64 days into RAM; a chunk loads at about 3.7 GB/s. |
| `obi_l1`, `obi_l10`, `mid_return`, `mid_price` stored | **not stored**, computed when read | They follow exactly from the stored grid state. Storing them would duplicate the truth. |
| `timestamp` | `ts` = the **grid point** time, not a message time | The age of the state is a separate column (`book_age_ms`). |
| 50 columns | 47 | 4 columns can be derived; `net_ofi_deep` was added later (decision 26, ADR 0002 A19) |
| `ask_price_0` naming | `ask_0_price` | the store's pattern |
| `update_count`, `book_age_ms` as features | diagnostics only | They encode Bybit's publication regime. On train days, at the switch on 2026-03-19, `update_count` shifts by +7.4σ, and `book_age_ms` mostly shows Bybit's push phase. |
| prices as integer ticks "if lossless" | verified lossless | Every stored price on all 583 days is a multiple of 0.1 $. `ticks / 10` reproduces the stored float64 exactly. |

## 2. End-to-end pipeline

Three things are stored on disk: the order book store, the feature cache with its daily statistics,
and (since phase 4) the label cache. Everything else is computed when a batch of samples is read.
Labels are made from the raw mid of the grid, next to the features and never from them.

```mermaid
flowchart TD
    A["Bybit archive<br/>daily snapshot + deltas"] -->|"hft ingest"| B[("Order book store<br/>one row per message")]
    B -->|"features stage"| C[("Feature cache<br/>200 ms grid, un-normalised")]
    C -->|"same pass"| S[("Daily statistics<br/>per representation")]
    C -->|"label_report stage, train days"| LE[("Label evidence")]
    C -->|"labels stage, 600 s, 20 bps"| Y[("Label cache")]
    C --> R["Sample reader, phase 5 (WindowDataset)<br/>windows, representation, z-score"]
    S --> R
    Y --> R
    R --> M["DeepLOB and baselines<br/>phases 6–7"]
    M --> E["Metrics and backtest<br/>phases 7–8"]
```

The steps below follow seven messages around noon of 2026-06-01 through the whole chain. The messages
are made up; the numbers derived from them are computed exactly as the code computes them (checked by
running it). Where a step summarises a whole day (diagnostics, statistics), the example shows the real
values of 2026-06-01 from the full-period run.

Each step ends with its output for the example and with where that output is kept: **on disk** (a
format and a path under `~/hft-data`) or **in memory only** (it exists while a stage or a batch is
running and is then discarded).

### 2.1 Ingest: one row per message [built, phase 2]

Bybit publishes each day as a file of messages: a snapshot of the whole book, followed by deltas that
each change a few price levels. A delta says nothing about the levels it does not touch, so the book
has to be rebuilt by replaying the file from the snapshot. The ingest does this on integer prices and
sizes, so nothing is rounded, and after every message it writes the best 10 levels per side as one
row.

The row also records whether the rebuilt book can be trusted. `valid` turns false when a message
breaks the sequence (a missing update id, time going backwards) and stays false until the next
snapshot restores the book. `segment` counts the stretches over which the book evolved without a
reset: it grows after a Bybit service restart, a resync or such a restoring snapshot. The file's
closing snapshot repeats the last state, and the ingest compares it with its own book, which checks
the replay of the whole day.

**Output in the example.** Seven rows of the store. Shown: `ts`, `valid`, `segment` and level 0;
`cts`, `u`, `seq` and levels 1–9 (36 more columns) are left out. The last column is an explanation,
not a stored column.

| Row | `ts` | `valid` | `segment` | `bid_0_price` | `bid_0_size` | `ask_0_price` | `ask_0_size` | What the message changed |
|---|---|---|---|---|---|---|---|---|
| m0 | 11:59:59.990 | true | 0 | 60000.0 | 1.5 | 60000.1 | 2.0 | (earlier state) |
| m1 | 12:00:00.050 | true | 0 | 60000.0 | 1.5 | 60000.1 | 2.0 | a deeper bid level only |
| m2 | 12:00:00.120 | true | 0 | 60000.0 | 2.5 | 60000.1 | 2.0 | 1.0 BTC added to the best bid |
| m3 | 12:00:00.180 | true | 0 | 60000.0 | 2.5 | 60000.1 | 0.5 | 1.5 BTC left the best ask (bought or cancelled) |
| m4 | 12:00:00.330 | true | 0 | 60000.0 | 2.5 | 60000.2 | 1.2 | the 60000.1 ask level emptied |
| m5 | 12:00:00.450 | true | 0 | 60000.0 | 2.8 | 60000.2 | 1.2 | 0.3 BTC added to the best bid |
| m6 | 12:00:03.000 | true | 0 | 60000.0 | 2.8 | 60000.2 | 1.0 | the first message after 2.55 s of silence |

**Stored: on disk.** One Parquet file per day (zstd), 46 columns (section 1.1), with a manifest that
records the raw file's sha256, the checks and the converting run:

```
~/hft-data/lob/bybit-spot-BTCUSDT/2026-06-01.parquet
~/hft-data/lob/bybit-spot-BTCUSDT/_manifest/2026-06-01.json
```

The real 2026-06-01 has 763,254 rows. The store is the input of everything below and is never
changed once verified.

Code: `hft.data.reconstruct`, `hft.data.convert`, `hft.data.verify`.

### 2.2 Blocks: where the data is continuous [built, phase 3]

A model looks at a window of past states and is judged on the price some seconds later. Both only
make sense if the data in between is continuous. When Bybit sends nothing for several seconds the
market still moves, and a window or a return spanning that silence would treat an unknown jump as an
ordinary step.

So the `features` stage first reads one day's rows and cuts them into blocks. A new block starts at a
row that comes more than 2 s after the previous one, at a `segment` change, and on both sides of an
invalid row; invalid rows get block −1 and are never used. A step of exactly 2 s does not break a
block. Nothing is deleted or filled in: the block id only tells the later steps where they must not
reach across.

In the example m0–m5 form one block, say block 41. m6 comes 2.55 s after m5, so it starts block 42.

**Output in the example.** One block id (int32) per row of the day:

```
row      m0   m1   m2   m3   m4   m5   m6
block    41   41   41   41   41   41   42
```

**Stored: in memory only,** while the `features` stage builds this day's grid (2.4). The grid keeps
the block id of each grid point, not of each row.

Code: `hft.data.gaps.block_ids`.

### 2.3 Order flow imbalance per message [built, phase 3]

Order flow imbalance (OFI) measures how the displayed liquidity at the best prices changed from one
message to the next. More size on the bid or less on the ask is buying pressure (positive); the
opposite is selling pressure (negative). The definition is Cont, Kukanov and Stoikov (2014). On the
bid side: if the best bid price rose, the whole new size counts; if it stayed, the change of size; if
it fell, minus the old size. The ask side is the mirror image (the full table is in
`hft.features.events`). Prices are compared as integer ticks, so "same price" is exact. The same
rules applied to each level 1–9 (the ranks below the best) and summed give `OFI_deep` per message
(decision 26, ADR 0002 A19). When a best price moves, every deeper rank shifts, so the price-move
branches count whole ranks (re-indexing).

It is computed per message, before the grid, because one 200 ms grid interval often holds several
messages. The states at two grid points would hide what happened between them: an order placed and
cancelled inside the interval leaves the state unchanged, yet it is activity. OFI is computed only
between two rows of the same block; the first row of a block has no predecessor and gets no value.

In the example:
- m1 changed only a deeper level: OFI 0;
- m2: bid price the same, size 1.5 → 2.5: OFI +1.0;
- m3: ask price the same, size 2.0 → 0.5: OFI +1.5 (less on offer is buying pressure);
- m4: the best ask price rose: OFI + the old ask size = +0.5;
- m5: bid size 2.5 → 2.8: OFI +0.3;
- m6 opens block 42: no OFI.

m1 has level-0 OFI 0; if the deeper bid level it changed lies within levels 1–9, its `OFI_deep` is
not zero. m4 moves the best ask, so it re-indexes the ask ranks. Levels 1–9 are not shown, so the
example leaves `OFI_deep` out.

**Output in the example.** One OFI value (float64, BTC) per row; m0's value depends on the row
before it:

```
row      m0    m1    m2    m3    m4    m5    m6
ofi      …     0.0  +1.0  +1.5  +0.5  +0.3   NaN
```

**Stored: in memory only,** while the `features` stage builds this day's grid. Only the sums per grid
interval are kept (2.4).

Code: `hft.features.events.ofi`.

### 2.4 The 200 ms grid: the feature cache [built, phase 3]

Messages arrive at irregular times, from several per millisecond to none for seconds, so "the last
100 messages" is not a fixed span of time. The stage therefore puts the day on a fixed clock: a grid
point every 200 ms from midnight. At grid point `g` it takes the book of the last message published
at or before `g` (`ts ≤ g`), so a point never contains anything from after `g`. Over the interval
since the previous point, `(g − 200 ms, g]`, it adds five numbers: the sum of OFI (`net_ofi`), the sum
of its absolute values (`absolute_ofi_sum`), the sum of `OFI_deep` (`net_ofi_deep`), the number of
messages (`update_count`) and the age of the book state (`book_age_ms`). The last two describe Bybit's publication rate rather than the market
and are kept as diagnostics only.

A point is usable only if all of this lies inside one block. It is marked unusable (block −1) if its
book comes from an invalid row, if it lies inside a silence longer than 2 s, or if it is the first
point of a block. The first point is excluded because its interval starts before the block, so its
OFI sums, and the return from the previous point, would reach across the break.

In the example:

| Grid point | Book of | `net_ofi` | `absolute_ofi_sum` | `update_count` | `book_age_ms` | Block |
|---|---|---|---|---|---|---|
| 12:00:00.200 | m3 | 2.5 | 2.5 | 3 (m1, m2, m3) | 20 | 41 |
| 12:00:00.400 | m4 | 0.5 | 0.5 | 1 (m4) | 70 | 41 |
| 12:00:00.600 … 02.800 | m5 | – | – | – | – | −1: inside the silence |
| 12:00:03.000 | m6 | – | – | – | – | −1: first point of block 42 |

`net_ofi_deep` is stored too, but is left out here (it needs levels 1–9).

The point at .600 shows the one property that depends on a later message. At .600 its book is only
150 ms old; it becomes unusable because m6 turns out to arrive 2.55 s after m5. A later message can
make a point unusable in this way, but it never changes a value.

Stored for each grid point: the time, the block id, the 20 prices as integer ticks (order `ask_0,
bid_0, ask_1, …`), the 20 sizes and the five interval numbers: 47 columns, one `.npy` file per column
and day (section 1.2). Unusable points are stored too, so row `j` is always the grid point
`first + j × 200 ms`. Nothing is normalised and nothing depends on a representation, so every
experiment reads the same files.

**Output in the example.** Four grid points as stored. Shown: level 0 of `price` and `size`; the
other 18 price and 18 size columns are left out. `ts` is stored as int64 nanoseconds since 1970
(12:00:00.200 is `1780315200200000000`); prices are integer ticks of 0.1 (600001 = 60000.1).

| `ts` | `block` | `price` ask_0 | `price` bid_0 | `size` ask_0 | `size` bid_0 | `net_ofi` | `absolute_ofi_sum` | `update_count` | `book_age_ms` |
|---|---|---|---|---|---|---|---|---|---|
| 12:00:00.200 | 41 | 600001 | 600000 | 0.5 | 2.5 | 2.5 | 2.5 | 3 | 20 |
| 12:00:00.400 | 41 | 600002 | 600000 | 1.2 | 2.5 | 0.5 | 0.5 | 1 | 70 |
| 12:00:00.600 | −1 | 600002 | 600000 | 1.2 | 2.8 | NaN | NaN | −1 | −1 |
| 12:00:03.000 | −1 | 600002 | 600000 | 1.0 | 2.8 | NaN | NaN | −1 | −1 |

An unusable point keeps its book but carries NaN or −1 in the interval columns, never 0.
`net_ofi_deep.npy` is left out of this table for the same reason as above.

**Stored: on disk.** One `.npy` file per column and day, read later as a memmap, so a batch reads
only the rows it needs. Next to them the stage writes a per-day diagnostics file and, once, the
cache's `meta.json`:

```
~/hft-data/cache/features/<key>/
  meta.json                     column names and order, tick, grid, depth, gap threshold,
                                schema version (2)
  date=2026-06-01/              ts.npy  block.npy  price.npy  size.npy  net_ofi.npy
                                absolute_ofi_sum.npy  net_ofi_deep.npy  update_count.npy
                                book_age_ms.npy
  diag/2026-06-01.json          descriptive diagnostics of the day
```

`<key>` is the runner's cache key: it changes when the `features` config, an input day or the code
changes. A day takes about 83 MB (192 bytes per point). The real 2026-06-01 has 431,991 grid points,
431,990 of them usable, in one block, from 763,254 messages; its diagnostics file holds these counts,
quantiles of the five interval columns and of `top10_changes`, and the `deep_ofi_sums`.

Code: `hft.features.grid.build_day`, `hft.features.stage`.

### 2.5 Daily statistics [built, phase 3]

The model gets z-scored inputs, `(x − mean) / σ`. Day D is scaled with the mean and σ of the five
days before it, D−5 … D−1, and never with D itself, which would use the day's future. The first five
days have no five earlier days; they are warm-up only.

So that five days of data need not be reread for every day, the stage keeps three numbers per
quantity once a day's cache is written: the count of its values at usable points, their mean, and
the sum of squared deviations from the mean (M2). The numbers of five days merge exactly into one
mean and σ (Chan's pairwise formula). This stays exact for prices near 100,000, where a plain sum of
squares would lose precision.

The numbers are kept for every representation an experiment may choose, in one pass:
- prices in USD (`raw`), in ticks from the mid (`ticks`) and in bps from the mid (`bps`);
- sizes in BTC (`raw`) and as `log(1 + size)` (`log1p`);
- each auxiliary column: `mid_return`, `obi_l1`, `obi_l10`, `net_ofi`, `absolute_ofi_sum`,
  `net_ofi_deep` and the two diagnostics.

All 20 price columns share one mean and σ, and so do all 20 size columns, so the levels keep their
order after scaling. Each auxiliary column has its own. The result is `stats/D.json`, a few kB a day.

Once every day is written, the stage merges D−5 … D−1 for every day and fails if the price or size σ
is zero: a book that did not move for five days is a data error.

**Output in the example.** The real statistics file of 2026-06-01 (5 of its 13 keys, rounded).
Price and size keys count 20 values per usable point (431,990 × 20 = 8,639,800); auxiliary keys one.

```json
{
  "price:raw":   {"count": 8639800, "mean": 72388.10, "m2": 7.971e12},
  "price:ticks": {"count": 8639800, "mean": -0.0683,  "m2": 1.208e10},
  "size:log1p":  {"count": 8639800, "mean": 0.0955,   "m2": 374159.7},
  "aux:obi_l1":  {"count": 431990,  "mean": -0.0302,  "m2": 142871.6},
  "aux:net_ofi": {"count": 431990,  "mean": -0.0054,  "m2": 217763.3}
}
```

The statistics that scale 2026-06-01 are the merge of 2026-05-27 … 05-31, for example: `price:ticks`
mean −0.092 and σ 30.37; `size:log1p` mean 0.098 and σ 0.222; `aux:obi_l1` mean 0.023 and σ 0.568;
`aux:net_ofi` mean 0.003 and σ 0.633.

**Stored: on disk** for the per-day numbers, as one JSON file per day, about 1 kB:

```
~/hft-data/cache/features/<key>/stats/2026-06-01.json
```

**In memory only** for the merge of five days: it is recomputed whenever a day is read, which costs
microseconds.

Code: `hft.features.normalize` (`day_stats`, `stats_for`), `hft.features.stage`.

### 2.6 Labels [built, phase 4]

The label is what the model learns to predict: whether the mid rose, fell or stayed within a
threshold over the next H seconds:

```
r = mid(t + H) / mid(t) − 1
UP if r > θ, DOWN if r < −θ, FLAT otherwise
```

The mid is `(ask_0 + bid_0) / 2` from the stored ticks, which is exactly the stored price. It never
comes from a representation or a normalised value, so the target is the same whatever input an
experiment uses. A label exists only if `t` is usable and `t + H` lies in the same block and the same
UTC day.

The comparison is exact: with `mid2 = ask_0 + bid_0` in ticks, `r > θ` is evaluated as
`(mid2[t+H] − mid2[t]) × 10⁴ > θ × mid2[t]`; the inequalities are strict (`|r| = θ` is FLAT).
`t + H` must lie in the same continuous run of `t`'s block.

In the example the mid is 60,000.05 at .200 and 60,000.10 at .400. With H = 600 s (the decided
value) the label of the point at .200 would need the mid at 12:10:00.200, which lies in block 42:
that point has no label. The same holds for every point of block 41 after 11:50:00.400, because its
horizon would end after .400, the block's last usable point. Inside block 42 a label exists: if the
mid were 60,000.10 at 12:00:23.000 and 60,130.00 at 12:10:23.000, then
r = 129.9 / 60,000.10 ≈ 21.65 bps, which is UP for the threshold of 20 bps; at 60,100.00
(≈ 16.65 bps) it would be FLAT.

H = 600 s (3,000 steps) and θ = 20 bps were set at the phase-4 gate from the `label_report`
evidence on train days (ADR 0003 A6): train 8.5 % DOWN, 83.1 % FLAT, 8.4 % UP. The real 2026-06-01
has 51,158 DOWN, 336,750 FLAT, 41,082 UP and 3,001 points without a label (the last 3,000 points of
the day and its first point).

**Output in the example.** One label (int8) per grid point of the day, in the same order as the
feature cache, so row `j` of the labels belongs to row `j` of the cache. Encoding: DOWN 0, FLAT 1,
UP 2, no label −1.

```
grid point   .200  .400  .600 … 02.800  03.000  …  23.000
y             −1    −1     −1      −1      −1   …     2
```

**Stored: on disk** (ADR 0003 C4). One file per day, separate from the feature cache, so a new
horizon or threshold rebuilds only the labels:

```
~/hft-data/cache/labels/<key>/meta.json            horizon, steps, threshold, grid, encoding; per day
                                                   points, first ts and (not for test days) class counts
~/hft-data/cache/labels/<key>/date=2026-06-01/y.npy
```

### 2.7 Samples [built, phase 5]

A sample is one decision point `t` on one day. Its input is the window of the 1500 grid points
ending at `t` (5 min, decided 2026-12-14; the paper uses 100, 20 s); its target is the label at `t`
(ADR 0002 A20). A decision point is valid if the whole window and the
horizon lie in one block and one UTC day and the label exists.

Validation and test use every valid point, as a system deciding every 200 ms would. Training uses
every fifth point (stride 5): in epoch `e` the points whose grid position since midnight is
`offset(e)` modulo 5, that is, the points `offset × 200 ms` after each whole second. The offsets of
each cycle of five epochs are a seeded permutation of 0–4, so every cycle uses every point exactly
once (ADR 0003 A3, ADR 0005 A2). Only the days of the requested split are read, and the test days
only by the final evaluation.

In the example, the first usable point of block 42 is 12:00:03.200 (the point at 03.000 is its
first point), so the first window of 100 points that fits ends at 12:00:23.000.

**Output in the example.** An index of (day, row) pairs, where row is the decision point's row in
the feature cache. The real 2026-06-01 starts at its first message, so its first grid point is
00:00:01.800 and 12:00:23.000 is row 216,106 (checked in the cache):

```
day          row       decision point   window rows
2026-06-01   216106    12:00:23.000     216007 … 216106     (training: offset 0, a whole second)
2026-06-01   216111    12:00:24.000     216012 … 216111     (training: offset 0)
```

**Training order (ADR 0005 A8).** The points of an epoch are not shuffled over all train days at
once: a random window touches a separate page of every column file, and with 37 GB of train days in
24 GB of memory a global shuffle was disk-bound (5.3 hours per epoch of the data path, ADR 0005
Measured). The train days are permuted from the run seed and the epoch and split into chunks of at
most 64 days, as evenly as possible (452 days: 4 × 57 and 4 × 56). A chunk's days are read into RAM
together, the epoch's points of those days are shuffled within the chunk, and then the next chunk
replaces it. Each epoch still uses exactly the points its offset selects.

**Stored: in memory only.** The index is rebuilt from the block ids and the labels each time a
dataset is created; the epoch's points are selected from it by the offset.

Code: `hft.datasets.windows.WindowDataset` (`eval_points`, `train_points`, `train_chunks`).

### 2.8 From cache rows to model input [built, phase 5]

Only now, for the samples of one batch, are the model inputs computed from the window's cache rows:
- **Level block.** The 40 level columns in the representation the experiment chose, ordered ask
  price, ask size, bid price, bid size for each level (decision 8). In ticks, the best ask at .200 is
  +0.5 and the best bid −0.5: half a tick from the mid.
- **Auxiliary block.** The columns the experiment chose:
  - `mid_return`, the change of the mid since the previous grid point (it needs one row before the
    window). At .400 it is 0.05 / 60,000.05 ≈ 8.3 · 10⁻⁷.
  - `obi_l1` and `obi_l10`, the size imbalance `(bid − ask) / (bid + ask)` at the best level and over
    10 levels. `obi_l1` at .200 is (2.5 − 0.5) / 3.0 = 0.67.
  - `net_ofi`, `absolute_ofi_sum` and `net_ofi_deep`, as stored.
- **Scaling.** Every column is z-scored with day D's statistics from D−5 … D−1. For an auxiliary
  column σ is at least the column's floor, so an unusually quiet stretch cannot blow its values up.

For one sample the output is a `W` × 40 level block and a `W` × K auxiliary block (`W` = 1500,
K ≤ 6), where K is the number of chosen auxiliary columns (0 for the original DeepLOB). The functions are the ones that
computed the statistics in 2.5, so the statistics and the inputs cannot disagree.

**Output in the example.** The row of the grid point at .200 for an experiment with price `ticks`,
volume `log1p` and auxiliary columns `obi_l1` and `net_ofi`, scaled with the real statistics for
2026-06-01 from 2.5. Shown: level 0 of the level block (4 of the 40 columns).

| Column | Cache value | Representation | z-score |
|---|---|---|---|
| ask_0 price | 600001 | +0.5 ticks | (0.5 + 0.092) / 30.37 = 0.019 |
| ask_0 size | 0.5 | log(1.5) = 0.405 | (0.405 − 0.098) / 0.222 = 1.38 |
| bid_0 price | 600000 | −0.5 ticks | (−0.5 + 0.092) / 30.37 = −0.013 |
| bid_0 size | 2.5 | log(3.5) = 1.253 | (1.253 − 0.098) / 0.222 = 5.19 |
| `obi_l1` | from the sizes | 0.667 | (0.667 − 0.023) / 0.568 = 1.13 |
| `net_ofi` | 2.5 | 2.5 | (2.5 − 0.003) / 0.633 = 3.94 |

Neither floor binds here: `obi_l1`'s floor is 0.250 and `net_ofi`'s 0.088, both below the σ.

A batch stacks such rows into float32 arrays: `W` = 1500 rows per sample, 40 level columns and K auxiliary
columns.

**Stored: in memory only.** Nothing normalised is ever written to disk. In training, loading a chunk
computes every row of its days once and holds the result in RAM (about 5 GB for 57 days,
read-only); a batch only gathers its windows from it (ADR 0005 A10), bitwise the same as computing
each window on its own. In evaluation the inputs are computed per batch from the memmaps in time
order and discarded after it (phase 7 moves evaluation to chunks of consecutive days). Training batches
are prepared on a pool of threads that share the chunk and are handed out in order, so the result
does not depend on the thread count (ADR 0005 A9).

Code: `hft.datasets.windows.WindowDataset.read`, which calls `hft.features.represent` and
`hft.features.normalize.zscore` and returns a `Batch` (level block, auxiliary block, `y`, `ts`);
`load_chunk` for the training chunk (the same functions, once per row);
`hft.datasets.producer.produce` for the threads.

### 2.9 Models and evaluation [planned, phases 6–8]

DeepLOB and the baselines turn each sample into class probabilities. Every prediction keeps its own
day and grid time, so it is matched to its label and to prices by time, never by position. Metrics
are computed per split and per day, and every model also reports calibration per class (decision 27,
ADR 0002 A21). The backtest buys at the ask, sells at the bid, and pays fees and latency; the fee is
Bybit's spot taker fee, 0.1 % per side (ADR 0003 A5).

**Output in the example.** One prediction per decision point (the probabilities are made up):

| `ts` | true label | predicted | p(DOWN) | p(FLAT) | p(UP) |
|---|---|---|---|---|---|
| 2026-06-01 12:00:23.000 | UP | UP | 0.12 | 0.31 | 0.57 |

From the predictions come the metrics (per split and per day) and the backtest's trades and P&L.

**Stored: on disk,** in the run's directory, next to its run record (`manifest.json`, `metrics.json`,
`run.log`):

```
~/hft-data/runs/<run_id>/
```

The file format of the predictions is set in phase 7.

### 2.10 Summary

| Step | Result | Kept | Status |
|---|---|---|---|
| 2.1 Ingest | one row per message, `valid`, `segment` | store, Parquet | built |
| 2.2 Blocks | block id per row | memory | built |
| 2.3 OFI | OFI and `OFI_deep` per message | memory | built |
| 2.4 Grid | 47 columns per 200 ms point | feature cache, `.npy` | built |
| 2.5 Statistics | count, mean, M2 per representation | `stats/D.json` | built |
| 2.6 Labels | DOWN / FLAT / UP per grid point | label cache, `.npy` | built |
| 2.7 Samples | (day, row) of each decision point | memory | built |
| 2.8 Model input | `W` × 40 and `W` × K per sample | memory | built |
| 2.9 Models and evaluation | predictions, metrics, P&L | run directory | phases 6–8 |

Where this differs from the hypothesis:
- **Labels are a separate branch, not a step after normalisation.** They depend only on the raw mid
  and never on a representation (D2).
- **Block ids come first, then per-message OFI, then the grid.** OBI and `mid_return` are computed
  from the grid state, when samples are read.
- **Statistics are computed once per day, for every representation.** Not per experiment or per
  sample.
- **Samples are selected before the transformation.** The transformation only touches the selected
  windows.

## 3. Normalisation, statistics and floors

- **Causal online statistics [built].** Day D is scaled with the merged statistics of days
  D−5 … D−1 (pairwise Chan merge). They are computed for every day, val and test included, because a
  live system would do the same; this is not leakage. The first 5 days are warm-up.
- **Per kind [decided, decision 14; statistics built].** One mean/std for all 20 prices and one for all
  20 sizes, so the ladder of levels survives scaling. Every auxiliary column has its own.
- **Statistic keys [built]:** `price:raw`, `price:ticks`, `price:bps`, `size:raw`, `size:log1p`, and
  `aux:<column>` for each of the 8 auxiliary columns.
- **Zero σ [built]:**
  - the level block fails the `features` stage if σ over D−5 … D−1 is 0 or not finite;
  - auxiliary columns use `max(σ, floor)` [built, applied when samples are read].
- **Floors [decided, ADR 0002 A18]:** for each of the six model auxiliary columns, half of its
  smallest 5-day rolling σ on train days. The floor is not added; it never binds on train.
  - Values from the full run: `mid_return` 5.6·10⁻⁶, `obi_l1` 0.250, `obi_l10` 0.176, `net_ofi`
    0.088 BTC, `absolute_ofi_sum` 0.078 BTC, `net_ofi_deep` 0.179 BTC.
  - Values chosen once from data, such as floors and thresholds, come from train only
    (`.claude/rules/data-separation.md`).

## 4. Configuration of an experiment [built, phase 5: the `dataset` config section, ADR 0005]

| Setting | Options | Note |
|---|---|---|
| `price` | `raw`, `ticks`, `bps` | `raw` = E0, the DeepLOB paper's input. Absolute USD distance equals ticks after z-scoring, so it is not an option. |
| `volume` | `raw`, `log1p` | |
| `aux` | any subset of `mid_return`, `obi_l1`, `obi_l10`, `net_ofi`, `absolute_ofi_sum`, `net_ofi_deep` | `()` = the original DeepLOB; `update_count` and `book_age_ms` are refused |

The same section holds the settings shared by every experiment: `window` (100), `train_stride` (5),
`train_chunk_days` (64, ADR 0005 A8) and the six σ floors.

The level block always keeps the layout `[ask_p, ask_s, bid_p, bid_s]` × 10 levels (decision 8).
Representations are never combined in one tensor.

## 5. Answers to the verification questions

1. **What is persisted.** The order book store (1.1) and, since phase 3, the feature cache with its
   statistics, diagnostics and the feature report (1.2), and, since phase 4, the label evidence and
   the label cache (1.3). All live under `~/hft-data`, outside the repo. [built]
2. **Built or planned.**
   - Built: ingest, store, block ids, OFI, grid cache, statistics, feature report, splits module,
     the runner's input identity, the label evidence (`label_report`) and the labels (phase 4),
     the sample index, the row transformation and the batch reading (phase 5).
   - Planned: models (phase 6), training,
     evaluation and ablation (phase 7), backtest (phase 8).
3. **Sufficient and representation-independent.** Yes, for every planned experiment: three price
   and two volume representations, six model auxiliary columns, labels for any horizon, and R1. The
   cache depends only on the grid, the depth and the gap threshold, which are part of its key. A new
   per-message aggregate needs one rebuild of about 2.5 minutes, as `net_ofi_deep` did (decision 26).
4. **Missing, redundant or wrongly named columns.** None are missing. Four redundant columns are
   dropped and two names corrected (1.4). Two columns are diagnostics only. `net_ofi_deep` was added
   after this review (decision 26).
5. **Order.** Correct as in section 2. Checks on the built code:
   - the validity review recomputed 3,000 random grid points per day from raw rows, with 0
     mismatches;
   - perturbation tests show that no value depends on later rows or later days;
   - the one exception is documented: whether a point lies inside a gap depends on when the next
     message arrives, which can only make a point unusable, never change a value.
6. **On demand without loss, leakage or overhead.**
   - Loss: none. Ticks are exact, and float32 sizes lose only digits below the float32 model's
     precision.
   - Leakage: none. Representations work within a row, `mid_return` uses the previous point of the
     same block, and the statistics come from D−5 … D−1.
   - Overhead: elementwise work once per row of a loaded chunk. The risk of random memmap reads
     from disk was real: a global shuffle needed 5.3 hours per epoch of the data path. Training
     therefore reads chunks of 64 days preloaded into RAM (ADR 0005 A8). The threads scaled poorly
     at `W` = 100 (A9's measurement), so the rows of a chunk are normalised once and a batch only
     gathers (A10): about 12× faster; at `W` = 1500 an epoch's data path takes about 15 minutes on
     one thread and 5.5 on four. The training time per run is measured in phase 6 (ADR 0002
     A20).
7. **Original intention of decision 23.** Yes: one un-normalised cache, representations and z-score
   on demand, and small statistics files, with no per-experiment normalised datasets. It is simpler
   than first proposed: no stored mid or derived auxiliary columns, `.npy` instead of Parquet, and
   one statistics pass for every representation.

## 6. Still open (not about storage)

- **Horizon and threshold:** decided at the phase-4 gate, 600 s and 20 bps (ADR 0003 A6); revisit
  only after the ablation (ADR 0002 C4).
- **Decision 19:** decided (ADR 0003 A3): stride 5 with a seeded per-epoch offset in training, every
  point in evaluation; built in phase 5.
- **Decision 32:** the thread count and queue depth of batch preparation: 4 and 8 since
  2026-12-15, from the phase-5 thread measurement; the phase-6 timing confirms them (ADR 0005 A9).
- **Decision 11:** fee decided (0.1 % per side, 20 bps round trip, ADR 0003 A5); latency, sizing and
  streak length open.
- **Decision 24:** margin, confidence level and block length, asked in the E0 plan.
