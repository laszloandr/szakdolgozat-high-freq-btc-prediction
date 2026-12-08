# Feature storage and the data pipeline: verified description

This is the corrected version of the developer's working hypothesis about decision 23 (feature
storage), written in the same structure. It describes the state as built and decided on 2026-12-08
(phase 3, PR #4; ADR 0002 A1–A18).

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
key: config, input day identities and code.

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
| `update_count.npy` | int32 `[n]` | 1 | **diagnostic only** (decision 21, ADR 0002 A16) |
| `book_age_ms.npy` | int32 `[n]` | 1 | **diagnostic only** (decision 21, ADR 0002 A16) |
| **total** | | **46** | about 188 bytes per point, 81 MB a day, 44 GiB in all |

Next to the day directories:
- `meta.json`: column names and order, tick, grid, depth, gap threshold, schema version;
- `stats/YYYY-MM-DD.json`: per-day sufficient statistics (count, mean, M2) over the day's usable
  points, for every representation (section 3);
- `diag/YYYY-MM-DD.json`: descriptive per-day diagnostics (message rate, usable share, quantiles of
  the aggregates).

A second stage, `feature_report`, writes `report.json` and `report.md`:
- a descriptive part over the full period;
- a modelling part from warm-up and train days only, which fails if it reads a later day.

### 1.3 Corrections to the 50-column hypothesis

| Hypothesis | Verified state | Why |
|---|---|---|
| daily Parquet | `.npy` memmaps | Training reads random windows from about 450 days (37 GB) with 24 GB of memory. A memmap reads only the touched pages; Parquet would decompress whole row groups. |
| `obi_l1`, `obi_l10`, `mid_return`, `mid_price` stored | **not stored**, computed when read | They follow exactly from the stored grid state. Storing them would duplicate the truth. |
| `timestamp` | `ts` = the **grid point** time, not a message time | The age of the state is a separate column (`book_age_ms`). |
| 50 columns | 46 | 4 columns can be derived |
| `ask_price_0` naming | `ask_0_price` | the store's pattern |
| `update_count`, `book_age_ms` as features | diagnostics only | They encode Bybit's publication regime. On train days, at the switch on 2026-03-19, `update_count` shifts by +7.4σ, and `book_age_ms` mostly shows Bybit's push phase. |
| prices as integer ticks "if lossless" | verified lossless | Every stored price on all 583 days is a multiple of 0.1 $. `ticks / 10` reproduces the stored float64 exactly. |

## 2. End-to-end pipeline

```
Bybit archive: daily snapshot + deltas                                   [built, phase 2]
        |
        v
Order book reconstruction, integrity checks, valid / segment              [built, phase 2]
        |
        v
Order book store: daily Parquet, one row per message, 46 columns          [built, phase 2]
        |
        v  phase 3, fixed order                                           [built]
1. block ids per row (gap > 2 s, segment change, invalid row)
2. per-message OFI (Cont–Kukanov–Stoikov), only between rows of one block
3. 200 ms grid: as-of state (last message with ts <= g);
   interval aggregates over (g - 200 ms, g], only from g's block;
   edge rule: the first grid point of every block is unusable
4. feature cache: daily .npy, 46 un-normalised columns
5. per-day statistics of every representation (one pass)
        |
        +------------------------------------------------+
        |                                                |
        v  phase 4                                       v  phase 5, on demand per experiment
Labels (a separate branch, never from features)    Sample index: split days and embargo,
mid from level-0 ticks -> r = mid(t+H)/mid(t) - 1  window + horizon in one block and one UTC day,
-> UP / FLAT / DOWN by threshold;                  valid label, stride (and offset)
-1 if t+H leaves t's block or day                         |
labels cache: y.npy                                       v
        |                                          per batch: read window rows (+1 previous row)
        |                                          -> price representation (raw / ticks / bps)
        |                                          -> volume representation (raw / log1p)
        |                                          -> derived auxiliary columns
        |                                             (mid_return, obi_l1, obi_l10)
        |                                          -> select auxiliary columns (model ones only)
        |                                          -> z-score with day D's statistics (D-5 … D-1)
        |                                                 |
        +--------------------+----------------------------+
                             v
               DeepLOB (level block 100 x 40, auxiliary block 100 x K) and baselines   [phases 6–7]
                             v
               predictions with their own timestamps -> metrics -> backtest            [phases 7–8]
```

Corrections to the hypothesis diagram:
- **Labels come before and beside the normalisation, never after it.** They depend only on the raw
  mid and never on a representation (D2).
- **Block ids come first, per row.** Per-message OFI comes next, before resampling. OBI and
  `mid_return` are computed after resampling, from the grid state.
- **The statistics are computed once per day for every representation, over all usable grid points
  of that day.** They are not computed per experiment or per sample.
- **Sample selection (window, horizon, stride) comes before the per-batch transformation.** The
  transformation then acts only on the selected windows, plus one previous row for `mid_return`.

## 3. Normalisation, statistics and floors

- **Causal online statistics [built].** Day D is scaled with the merged statistics of days
  D−5 … D−1 (pairwise Chan merge). They are computed for every day, val and test included, because a
  live system would do the same; this is not leakage. The first 5 days are warm-up.
- **Per kind [decided, decision 14; statistics built].** One mean/std for all 20 prices and one for all
  20 sizes, so the ladder of levels survives scaling. Every auxiliary column has its own.
- **Statistic keys [built]:** `price:raw`, `price:ticks`, `price:bps`, `size:raw`, `size:log1p`, and
  `aux:<column>` for each of the 7 auxiliary columns.
- **Zero σ [built]:**
  - the level block fails the `features` stage if σ over D−5 … D−1 is 0 or not finite;
  - auxiliary columns use `max(σ, floor)` [decided, applied in phase 5].
- **Floors [decided, ADR 0002 A18]:** for each of the five model auxiliary columns, half of its
  smallest 5-day rolling σ on train days. The floor is not added; it never binds on train.
  - Values from the full run: `mid_return` 5.6·10⁻⁶, `obi_l1` 0.250, `obi_l10` 0.176, `net_ofi`
    0.088 BTC, `absolute_ofi_sum` 0.078 BTC.
  - Values chosen once from data, such as floors and thresholds, come from train only
    (`.claude/rules/data-separation.md`).

## 4. Configuration of an experiment [decided, built in phase 5]

| Setting | Options | Note |
|---|---|---|
| `price` | `raw`, `ticks`, `bps` | `raw` = E0, the DeepLOB paper's input. Absolute USD distance equals ticks after z-scoring, so it is not an option. |
| `volume` | `raw`, `log1p` | |
| `aux` | any subset of `mid_return`, `obi_l1`, `obi_l10`, `net_ofi`, `absolute_ofi_sum` | `()` = the original DeepLOB; `update_count` and `book_age_ms` are refused |

The level block always keeps the layout `[ask_p, ask_s, bid_p, bid_s]` × 10 levels (decision 8).
Representations are never combined in one tensor.

## 5. Answers to the verification questions

1. **What is persisted.** The order book store (1.1) and, since phase 3, the feature cache with its
   statistics, diagnostics and the feature report (1.2). Both live under `~/hft-data`, outside the
   repo. [built]
2. **Built or planned.**
   - Built: ingest, store, block ids, OFI, grid cache, statistics, feature report, splits module,
     the runner's input identity.
   - Planned: labels (phase 4), sample index and per-batch transformation (phase 5), models
     (phase 6), training, evaluation and ablation (phase 7), backtest (phase 8).
3. **Sufficient and representation-independent.** Yes, for every planned experiment: three price
   and two volume representations, five model auxiliary columns, labels for any horizon, and R1. The
   cache depends only on the grid, the depth and the gap threshold, which are part of its key. A new
   per-message aggregate, for example a multi-level OFI, would need a rebuild of about 2 minutes.
4. **Missing, redundant or wrongly named columns.** None are missing. Four redundant columns are
   dropped and two names corrected (1.3). Two columns are diagnostics only.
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
   - Overhead: elementwise work per batch, negligible next to DeepLOB. The one open risk is random
     memmap reads from disk when the train days exceed memory; phase 5 measures throughput before
     any optimisation.
7. **Original intention of decision 23.** Yes: one un-normalised cache, representations and z-score
   on demand, and small statistics files, with no per-experiment normalised datasets. It is simpler
   than first proposed: no stored mid or derived auxiliary columns, `.npy` instead of Parquet, and
   one statistics pass for every representation.

## 6. Still open (not about storage)

- **Horizon candidates and threshold:** set at the phase-4 gate from train evidence.
- **Decision 19:** stride and per-epoch offset (proposed).
- **Decision 20:** window length and multi-scale input (proposed).
- **Decision 11:** fees, latency and sizing.
- **Decision 24:** margin, confidence level and block length, asked in the E0 plan.
