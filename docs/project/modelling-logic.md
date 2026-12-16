# Modelling logic: from order book to result

The whole flow in one place, for a data scientist who sees the project for the first time. It
describes the **target state** (what the refactored pipeline does) and, for each step, what is kept
from the original code. Defects of the original code are not repeated here (`known-defects.md`).

Status markers:
- **decided**: a value or rule fixed by the developer;
- **required**: a requirement the developer set (2026-12-07). Optional features are built, and
  experiments decide whether they are used;
- **open**: a developer decision is still needed;
- **proposed**: a suggestion that is not part of the plan until the developer accepts it.

The decisions behind the feature pipeline and the experiments are recorded in
`adr/0002-feature-representation-and-ablation.md`, those behind the labels and the fee in
`adr/0003-labels-decision-points-and-threshold-evidence.md`.

**2026-12-16 (ADR 0008):** the project moves to the Binance perpetual and second-based data, with a trading
horizon of at least 5, ideally 10 minutes. This document describes the flow as built and planned on
Bybit spot. Sections 1–8 and 11 change with the new source, which is still open; the rules against
look-ahead do not.

## Glossary

Short definitions; the sections below give the details. Units in brackets.

**Data and time**

| Term | Meaning |
|---|---|
| order book (LOB) | The resting buy orders (bids) and sell orders (asks), grouped by price level. |
| level `i` | The `i`-th best price on a side; level 0 is the best bid or best ask. 10 levels per side are stored. |
| best bid / best ask | The highest buy price / the lowest sell price (`bid_0_price`, `ask_0_price`). |
| size | The base-asset quantity resting at one level [BTC]. |
| tick | The smallest price step: 0.1 $ throughout the data. |
| spread | `ask_0_price − bid_0_price`; almost always one tick here. |
| mid | `(bid_0_price + ask_0_price) / 2`, raw Float64. Labels come from it, computed exactly in integer half-ticks (`ask_0 + bid_0`). |
| message | One Bybit update of the book (snapshot or delta). The store keeps one row per message: the top 10 levels after applying it. |
| `ts` | Bybit's push time of a message, UTC, in milliseconds. The only clock; never a model input. |
| publication regime | How often Bybit pushes: every ~200 ms before 2026-03-19, every ~100 ms from then on. Quiet intervals are skipped. |
| snapshot / delta | A full 200-level book / a change to some levels. |

**Continuity**

| Term | Meaning |
|---|---|
| `valid` | Row flag: false while the rebuilt book is not known to equal Bybit's. |
| `segment` | Counter within a day that grows at a Bybit restart or resync; rows of different segments are not continuous. |
| gap | More than 2 s between two consecutive messages; treated as unknown data. |
| block | A stretch of rows (and grid points) with no gap, no segment change and no invalid row. A window and its label horizon must lie in one block. |
| block id, −1 | Number of the block a row or grid point belongs to; −1 means unusable (in a gap, invalid, or the first point of a block). |
| edge rule | The first grid point of every block is unusable, so its interval and its `mid_return` never reach into another block (decision 22). |

**The 200 ms grid**

| Term | Meaning |
|---|---|
| grid point `g` | One of the fixed times 00:00:00.0, 00:00:00.2, … of a day (decision 13). |
| as-of row | The last message with `ts ≤ g`. The book at `g` is the book after that message: known at `g`, so causal. |
| interval | `(g − 200 ms, g]`: the time since the previous grid point. The interval aggregates summarise the messages in it. |
| causal | Uses only information available at the time it is used. |

**Order book quantities and auxiliary features**

| Name | Meaning | Unit | Example |
|---|---|---|---|
| OBI (order book imbalance) | How much more size rests on the bid than on the ask, now: `(bid − ask) / (bid + ask)`. | −1 … +1 | bid 3, ask 1 → +0.5 |
| `obi_l1` | OBI with the best level only. | −1 … +1 | |
| `obi_l10` | OBI with the sizes summed over levels 0–9. | −1 … +1 | |
| OFI (order flow imbalance) | How the best bid and best ask changed from one message to the next: liquidity added at the bid or removed from the ask is positive (Cont–Kukanov–Stoikov rules, section 3.3). OBI is the state; OFI is the change that produced it. | BTC | best bid size 5 → 8 at the same price: +3 |
| `net_ofi` | Sum of the per-message OFI over the interval. Net buying (+) or selling (−) pressure in the last 200 ms. | BTC | +13 then −13 → 0 |
| `absolute_ofi_sum` | Sum of the absolute per-message OFI over the interval: how much the top of the book moved, regardless of direction. | BTC | +13 then −13 → 26 |
| `net_ofi_deep` | The same OFI rules applied to each level 1–9 (ranks below the best), summed, then summed over the interval. Flow below the best level, which `net_ofi` does not see. A best-price move re-indexes the ranks and adds their whole size (decision 26, ADR 0002 A19). | BTC | bid level 3 size 4 → 6 at the same price: +2 |
| `update_count` | Number of Bybit messages in the interval, including those that only changed levels below the top 10. Publication activity, not the number of trades or orders. **Diagnostic only, never a model input** (decision 2026-12-08). | count | 0, 1 or 2 |
| `top10_changes` | Diagnostic only: messages in the interval that changed one of the stored 10 levels. | count | |
| `book_age_ms` | Time since the as-of message: `g − ts`. How old the book state at `g` is. It mostly reflects Bybit's push timing. **Diagnostic only, never a model input** (decision 2026-12-08). | ms | message at …00.347, `g` = …00.400 → 53 |
| `mid_return` | `mid[g] / mid[previous g] − 1`: the mid's move over the last 200 ms. | ratio | 60,000 → 60,000.05: +8.3·10⁻⁷ |
| trade flow | Executed trades and their aggressor side. Not in this archive (decision 12); OFI is not trade flow. | | |

**Model inputs**

| Term | Meaning |
|---|---|
| level block | The `W × 40` input: `W` grid points (1500 decided; the paper 100) × 10 levels × `[ask_p, ask_s, bid_p, bid_s]` (decision 8). |
| auxiliary block | Optional `W × K` input of the auxiliary features above; it joins DeepLOB before the LSTM. |
| price representation | What a price column means: `raw` (the price), `ticks` (signed distance from the mid in ticks) or `bps` (signed distance from the mid in basis points). |
| volume representation | What a size column means: `raw` (BTC) or `log1p` (`log(1 + size)`). |
| bps (basis point) | 0.01 % = 10⁻⁴. |
| window `W` | The input history of a sample: `W` = 1500 grid points (5 min), decided on 2026-12-14 (decision 20, ADR 0002 A20); the paper uses 100 (20 s). |

**Normalisation**

| Term | Meaning |
|---|---|
| z-score | `(x − mean) / std`. |
| causal 5-day statistics | Day D is scaled with the mean and std of days D−5 … D−1 only (`k` = 5); never with D or later days. |
| warm-up | The first 5 days: they provide statistics, never samples. |
| per kind | One mean/std for all 20 price columns and one for all 20 size columns (decision 14); each auxiliary column has its own. |
| rolling σ | The std over D−5 … D−1 that actually scales day D. |
| σ floor | Lower bound on an auxiliary column's σ: `max(σ, floor)`, so a nearly constant column cannot explode (decision 15). The level block has none. |
| sufficient statistics | count, mean and M2 per day; enough to merge days exactly (Chan formula). |

**Labels, samples, splits**

| Term | Meaning |
|---|---|
| horizon `H` | How far ahead the label looks: 600 s (10 min, 3,000 grid steps), set at the phase-4 gate (ADR 0003 A6). |
| forward return `r` | `mid(t + H) / mid(t) − 1`, computed exactly from the level-0 ticks. |
| threshold | Size of `r` up to which the label is FLAT (strict: \|r\| equal to the threshold is FLAT): 20 bps, the round-trip fee (ADR 0003 A5, A6). |
| UP / FLAT / DOWN | The three classes. |
| decision point `t` | A grid point at which the model predicts. |
| stride | Which decision points become samples: every 5th in training, every one in evaluation (decision 19). The distance between two samples. |
| row step | The distance between two rows inside one sample's window: 1 = every 200 ms, 15 = every 3 s (ADR 0006). Same in training and inference. |
| batch size `B` | Samples per weight update. |
| epoch | One pass over the epoch's training samples (every `stride`-th point, with another offset each time). |
| warm-up / train / val / test | Date ranges in time order. Train fits; val selects; test is opened once at the end. |
| embargo | Days left out between splits, so no sample sees the next split. |

**Experiments and evaluation**

| Term | Meaning |
|---|---|
| baseline | A trivial predictor (`majority`, `stratified`, `persistence`, `imbalance_l1`) that DeepLOB must beat. |
| E0 … E8 | The ablation sequence: one input change at a time; E8 adds `net_ofi_deep` (section 9.1). |
| R1 | Experiment: train on both regimes or on the 100 ms regime only. |
| σ floor | (see Normalisation) For each model auxiliary column, half of its smallest train rolling σ; never binds on train. |
| directional F1 | Mean of the UP and DOWN F1 scores; the selection metric (decision 24). |
| utility | The value of a decision given what happened: correct +1, missed −0.1, signal on FLAT −1.3, opposite −3.6 (ADR 0006 A7). |
| coverage | The share of points at which the model gives a direction. |
| directional cluster | A stretch in which the recent predictions mostly agree on one side, found causally (ADR 0006 A8). |
| shuffled-days null | The same clusters scored with another day's labels: separates being right from being persistent. |
| block bootstrap | Resampling whole runs of days to get a confidence interval that respects dependence between days. |
| seed | The number that fixes random initialisation and shuffling; 5 per configuration. |
| fee | Bybit spot taker fee, 0.1 % per side, 20 bps a round trip (ADR 0003 A5). |
| calibration | Whether predicted probabilities match observed frequencies: a reliability table and the expected calibration error per class (decision 27, ADR 0002 A21). |

## 0. The question

Can the BTC-USDT limit order book predict whether the mid price will be lower, about the same or
higher after a short time `H`; and if it can, does that make money after costs?

- Model under test: DeepLOB (CNN + Inception + LSTM).
- References: four simple baselines (section 8) and buy-and-hold (section 11).
- A number is a result only if it was produced under `evaluation-protocol.md`.

## 1. Input data: the Bybit order book (built, phase 2)

- Source: Bybit's public spot BTCUSDT archive, 2025-05-01 → 2026-12-04, 583 days (**decided**,
  ADR 0001). One file per day: a 200-level snapshot followed by deltas.
- `hft ingest` replays every message onto the full book, checks the day's closing snapshot against
  the rebuilt book, and writes **one row per message**: the best 10 levels per side (price and size,
  Float64).
- `ts` is Bybit's push time, a UTC timestamp in milliseconds. It is the only clock. It is used to
  order, grid, split and align data; it is **not** a model input.
- Result: 343 million rows, 22 GB of Parquet, one immutable file per day.

Kept from the original: 10 levels; the order book as the only input.

## 2. Data quality and continuity (built in phases 2–3)

Three kinds of information say whether data can be trusted. They live in different places:

| What | Where | Meaning |
|---|---|---|
| `valid` | column, **every row** | false while the local book is not known to equal Bybit's. 0 such rows in the full period. |
| `segment` | column, **every row** | 0, 1, 2, … within a day; grows when Bybit restarts or resyncs. Rows of different segments are not continuous. 29 days have 2–4 segments. |
| gap | **not stored**; derived from two neighbouring rows | `ts[i+1] − ts[i] > 2 s` (**decided**). A gap is a property *between* rows, so it cannot be a column of one row. 218 gaps on 90 days. |
| per-day summary | `_manifest/<day>.json` | counts of invalid rows, segments, gaps, check results for the whole day |

`hft.data.gaps` (phase 3) turns these into one **block id** per row: a block is a stretch of rows
with no gap, no segment change and no invalid row. Example: rows at 10:00:00.0 … 10:00:07.0, then
nothing until 10:00:12.0 (a 5 s gap): everything up to 10:00:07.0 is block 0, everything from
10:00:12.0 is block 1, and grid points that fall inside the gap belong to no block.

Rule used everywhere downstream: **a sample's input window and its label horizon lie inside one
block.** Nothing is filled in across a gap.

## 3. One time grid: 200 ms, and what happens between grid points (built, phase 3)

### 3.1 The grid (decided, decision 13)

**Problem.** Bybit pushes on a 200 ms grid up to 2026-03-18 and on a 100 ms grid from 2026-03-19, and
skips an interval when the book did not change. "100 rows" therefore means a different amount of time
in the two periods, while the model needs a fixed time step.

**Rule.** Every day gets grid points at 00:00:00.0, 00:00:00.2, 00:00:00.4, … (at most 432,000 a day).
The value at grid point `g` is the book after the **last message with `ts ≤ g`**.

Example, 100 ms period:

| message `ts` | 12:00:00.301 | 12:00:00.398 | 12:00:00.502 | 12:00:00.597 |
|---|---|---|---|---|
| used for grid point | — | **12:00:00.4** | — | **12:00:00.6** |

- In the 100 ms period this keeps roughly every second message: the state at each 200 ms point.
  It is not "drop every second row". Rows are irregular, and the rule picks by time.
- In the 200 ms period roughly every message becomes one grid point. If Bybit skipped an interval
  (book unchanged), the grid point repeats the last state. That is the true state, not an estimate.
- **Why `ts ≤ g` is causal:** at 12:00:00.4 a trader can only know messages published by
  12:00:00.4. Taking the message of 12:00:00.502 would use information from the future.
- Grid points inside a gap (> 2 s without a message) get no block (section 2) and are never used.
- **Edge rule (decided, decision 22):** a grid point is usable only if the previous grid point is in
  the same block, so the first grid point of every block is dropped. Its interval may hold the block's
  first message, whose OFI is undefined, and its mid return would need a point from another block.
  The rule is the same for every feature configuration, so every experiment sees exactly the same
  samples.

### 3.2 What the end-of-interval state loses (required, 2026-12-07)

The state at `g` is the book after the last message of the interval. Every message before it in the
same interval is invisible in that state. Example, best prices unchanged throughout:

| `ts` | bid size | ask size | per-message OFI |
|---|---|---|---|
| 12:00:00.000 | 5 | 5 | — |
| 12:00:00.100 | 15 | 2 | +13 |
| 12:00:00.200 | 5 | 5 | −13 |

The states at 12:00:00.0 and 12:00:00.2 are identical, so the snapshots alone show nothing. In fact
10 BTC were added at the bid and 3 BTC removed at the ask, then all of it reversed. The interval
aggregates in section 3.4 keep this: `net_ofi = 0`, `absolute_ofi_sum = 26`, `update_count = 2`, closing
OBI = 0.

### 3.3 Order flow imbalance, per message (required)

OFI is computed on **consecutive stored messages of the same block, before resampling**. Each Bybit
message is the finest level the archive has. One message may aggregate several underlying order book
events, so "per message" is not "per event".

For messages `n−1 → n`, with `Pᵇ, qᵇ` the best bid price and size and `Pᵃ, qᵃ` the best ask
(Cont, Kukanov and Stoikov 2014):

| Best bid | bid contribution `eᵇ` |
|---|---|
| price up (`Pᵇₙ > Pᵇₙ₋₁`) | `+qᵇₙ` |
| price unchanged | `qᵇₙ − qᵇₙ₋₁` |
| price down | `−qᵇₙ₋₁` |

| Best ask | ask contribution `eᵃ` |
|---|---|
| price up (`Pᵃₙ > Pᵃₙ₋₁`) | `+qᵃₙ₋₁` |
| price unchanged | `−(qᵃₙ − qᵃₙ₋₁)` |
| price down | `−qᵃₙ` |

`OFIₙ = eᵇ + eᵃ`, in BTC. Positive means buying pressure (more bid, less ask).

- **Why not just the size difference:** if the best bid moves from 60,000.0 to 60,000.1 $ while the
  best size goes from 5 to 3 BTC, the 3 BTC are a new, higher bid level. That is +3 BTC of buying
  interest, not −2 BTC, because the 5 BTC and the 3 BTC sit at different prices.
- **OFI is not trade flow.** It is the net change of displayed liquidity at the top of the book, from
  placements, cancellations and executions together. The archive has no trades (decision 12), so
  these causes cannot be separated.

### 3.4 Interval aggregates (required as options; inclusion decided by experiment)

For each grid interval `(g − 200 ms, g]`, using only messages of `g`'s block:

| Column | Definition | Kind |
|---|---|---|
| `net_ofi` | `Σ OFIₙ` over the interval's messages | flow, signed |
| `absolute_ofi_sum` | `Σ |OFIₙ|` | flow magnitude |
| `net_ofi_deep` | `Σ OFI_deepₙ`, levels 1–9 (decision 26) | flow below the best level, signed |
| `update_count` | number of messages in the interval, including those that change only levels below the top 10 (22–23 % of messages on measured days) | publication activity, **not** event count |
| `book_age_ms` | `g − ts` of the as-of message | diagnostic only (section 3.5) |

- **An empty interval inside a block is an observation, not a gap.** Bybit skips an interval only
  when the book did not change. So `update_count = 0`, `net_ofi = absolute_ofi_sum = 0`, and `book_age_ms`
  grows, all of which is true.
- **Missing information is never written as zero activity.** Grid points in a gap, before a block's
  first message or at a block's first grid point (decision 22) have block −1 and are never used.
  Nothing is computed across a block boundary.

### 3.5 The publication-regime switch (required analysis)

The switch on 2026-03-19 doubles the number of messages per second. That changes what some features
mean:

- `update_count` roughly doubles, so a higher count can mean "Bybit publishes more often" rather than
  "the market is busier".
- `absolute_ofi_sum` may change scale: with more, smaller messages, fewer opposite movements within one
  message cancel each other.
- `book_age_ms` is bounded by about 200 ms before the switch and about 100 ms after it in busy
  periods.

A descriptive diagnostic over the full period documents the switch (date, message rates, data
quality); it informs no modelling choice. Everything below that decides something uses **train
days only** and is judged on val. Train contains both regimes by design (section 6).

Required before any of them is used as a model input:
1. Compare their distributions in the two regimes on train days, before and after normalisation.
2. Check whether the 5-day z-score removes the shift. The days 2026-03-19 … 03-23 are normalised
   with statistics that mix the two regimes.
3. Ask whether a model could learn the regime instead of the market. For example: can the normalised
   features predict which regime a day belongs to?
4. Report predictive results per regime where the splits allow it (train; val and test lie in the
   100 ms regime).
5. **Outcome (decided 2026-12-08, decision 21; ADR 0002 A16–A17).**
   - The switch is a Bybit service restart at 2026-03-19 06:59:30.958 UTC, so no grid interval
     spans it.
   - On train days only `update_count` and `book_age_ms` shift. On the switch day the normalised
     `update_count` moves by +7.4σ, decaying over five days. `book_age_ms` mostly shows Bybit's push
     phase.
   - Both are therefore **diagnostics only, never model inputs**.
   - The model's inputs (`mid_return`, both OBIs, `net_ofi`, `absolute_ofi_sum`, ticks, sizes) show
     no shift beyond ordinary day-to-day variation, so nothing is rescaled and no day is made warm-up
     again.
   - `net_ofi_deep` was added later (decision 26); the same check on 2026-12-12 shows no shift
     either (mean shift within ±0.01σ on 2026-03-17 … 03-23, ADR 0002 A17).

## 4. Inputs to DeepLOB (cache and statistics built in phase 3; applied when read, phase 5)

The model gets two inputs per sample: the **level block**, a `W × 40` matrix in the original
layout (`W` = 1500, decision 20), and optionally an **auxiliary block**, `W × K`. What the numbers in them mean is
configured, so that one DeepLOB implementation can be trained on each variant.

### 4.1 Level block: 40 columns (layout decided, decision 8)

10 levels × `[ask_p, ask_s, bid_p, bid_s]`, levels 0…9. The layout never changes; only the meaning of
the price columns and of the size columns does.

**Price representation (required: three options, one per model):**

| `price` | Value | Example (mid 60,000 $, ask 60,004.2 $, tick 0.1 $) |
|---|---|---|
| `raw` | price | 60,004.2 |
| `ticks` | `(price − mid) / tick` | +42 |
| `bps` | `(price / mid − 1) × 10⁴` | +0.70 |

- `raw` is the DeepLOB paper's input and the reference point (E0). Its weakness: after the z-score all
  20 prices are nearly equal. With BTC at 60,000 $, a 5-day mean of 61,000 $ and a σ of 2,000 $, every
  price is about −0.5 and one tick is about 0.00005, so the book's shape sits in the 4th–5th decimal.
- `ticks` shows the book's shape in the exchange's own units. The tick is 0.1 $ on every stored day
  (measured over all 583 days), and the 10 levels span a median of 25–126 ticks per side per day.
- `bps` shows the same distance relative to the price level. The mid ranges from 41,863 $ to 126,193 $
  over the period, so one tick is 0.008–0.024 bps, and the same 50-tick distance is 1.00 bps at
  50,000 $ and 0.33 bps at 150,000 $.
- **Absolute USD distance (`price − mid`) is not a fourth option.** With a constant tick it is
  `ticks × 0.1`, and the z-score makes the two identical (the level block has no σ floor).
- **Never two representations in one tensor.** That would be redundant, would break the 1×2
  price–size pairing, and would make no single representation's effect measurable.

**Volume representation (required: two options):**
- `raw`: size in BTC;
- `log1p`: `log(1 + size)`, which compresses the long tail. The level-0 median is about 1.2 BTC and
  the level-9 median about 0.013 BTC.

### 4.2 Auxiliary block: `K` columns (K ≤ 6), each optional (required as options)

| Column | Definition | Source |
|---|---|---|
| `mid_return` | `mid[t] / mid[t−1] − 1` between neighbouring grid points of one block, from raw Float64 mid | grid |
| `obi_l1` | `(bid_0_size − ask_0_size) / (bid_0_size + ask_0_size)` | as-of state |
| `obi_l10` | the same with sizes summed over levels 0–9 | as-of state |
| `net_ofi`, `absolute_ofi_sum`, `net_ofi_deep` | section 3.4 | per-message rows |

- `update_count` and `book_age_ms` are refused as model inputs (decision 21).
- **Why `mid_return` is needed with `ticks` or `bps`:** relative prices remove the price level. If mid
  goes 60,000 → 60,010 → 60,020 and the ask stays 1 $ above it, the level block is identical at the
  three points although the market rose 20 $. `mid_return` puts that movement back.
- OBI describes the current state; OFI describes the flow that produced it. OBI always uses raw sizes,
  whatever the volume representation.
- The baseline `imbalance_l1` uses the same quantity as `obi_l1`.
- The columns appear in a fixed order defined in code, and `meta.json` lists them.

### 4.3 Causal normalisation (decided: k = 5)

- Every column, in both blocks, is z-scored `(x − mean) / std` with the mean and std of the same column
  (after its representation) over the grid points of days D−5 … D−1 only. The statistics are fixed for
  the whole of day D and move forward one day at a time.
- The first 5 days (2025-05-01 … 05-05) are warm-up: they provide statistics, never samples.
- **Level block: per kind (decided, decision 14).** One mean/std for all 20 prices, one for all 20
  sizes. The z-score is then a single shift and scale per kind, so the levels keep their order
  (ask_9 > … > ask_0 > bid_0 > … > bid_9) and the distances between levels keep their ratios. Per
  column would shift every level to mean 0 separately and erase the ladder. Auxiliary columns get one
  pair each: they are different quantities.
- **Zero or near-zero std (decided, decision 15).** A zero std is a data error only for the raw book:
  pooled over 20 prices or 20 sizes and 5 days it cannot be 0 unless the data is broken, so the stage
  fails. An auxiliary column can legitimately be (nearly) constant, for example `update_count` with
  perfectly regular publication or `book_age_ms` with messages exactly on the grid. It is scaled by
  `max(std, sigma_floor[col])` (not added: the floor only replaces a smaller std). The floor is half
  of the column's smallest 5-day rolling std on train days (decided 2026-12-08), so it never binds
  on train. On the full-period run (train days) this gives `mid_return` 5.6·10⁻⁶, `obi_l1` 0.250, `obi_l10` 0.176, `net_ofi` 0.088 BTC, `absolute_ofi_sum` 0.078 BTC and `net_ofi_deep` 0.179 BTC (decided
  2026-12-12, ADR 0002 A18–A19). The floors are chosen from **train
  days only**, so no val or test information enters the normalisation. A day on which a floor binds is
  recorded, not hidden.
- **Storage (decided, decision 23).** Stored per day: one un-normalised, representation-independent
  grid in `.npy` files, 47 columns (schema version 2), about 192 bytes per point, 83 MB a day,
  about 45 GiB (48 GB) in all. It holds `ts`, the block id, 20 prices as
  integer ticks, 20 sizes, `net_ofi`, `absolute_ofi_sum`, `net_ofi_deep` (decision 26),
  `update_count` and `book_age_ms`.
  - Computed when samples are read: the mid (from the level-0 ticks, exactly the raw mid that the
    labels use), `mid_return`, OBI, the representation and the z-score.
  - The per-day statistics for every representation are computed in one pass.
  - These rolling statistics are causal (only earlier days), so they are computed for every day, val
    and test included. That is not leakage, because a live system would do the same. Values chosen
    once from data, such as the σ floors and the label threshold, come from train only.

Kept from the original: pooled statistics from the previous `k` days, `k = 5`.

Not used yet: trades. Traded volume and the aggressor side are among the strongest short-term
signals, but the order book archive has none; a trades source is decision 12.

## 5. Label (built, phase 4)

For each decision time `t`:

```
r = mid(t + H) / mid(t) − 1          raw mid, never features
UP if r > +threshold, DOWN if r < −threshold, FLAT otherwise (strict: |r| = threshold is FLAT)
```

- **Computed exactly:** `mid2 = ask_0 + bid_0` in integer ticks (twice the mid),
  `d = mid2[t+H] − mid2[t]`, and `r > θ` is evaluated as `d × 10⁴ > θ_bps × mid2[t]`. The label
  function refuses float input, so a normalised array cannot reach it (ADR 0003 C7).
- **Decided (phase-4 gate, 2026-12-12, ADR 0003 A6): H = 600 s (3,000 grid steps), threshold
  20 bps.** Example: mid(12:00:00) = 60,000.00; mid(12:10:00) = 60,150.00 → r = +25 bps → UP;
  60,090.00 → +15 bps → FLAT; 60,120.00 → exactly +20 bps → FLAT (1 bps = 0.01 %).
- **Why 20 bps:** it is the round-trip fee (Bybit spot taker, 0.1 % per side, ADR 0003 A5), so UP
  means "buying now and selling at the horizon clears the fee" (before latency). The spread adds
  only about 0.01 bps.
- No label (−1) unless `t` is usable and `t + H` lies in the same continuous run of `t`'s block and
  in the same UTC day (gap, segment change, end of day). 99.1 % of usable grid points have a label
  at 10 minutes.
- **Train classes:** 8.5 % DOWN, 83.1 % FLAT, 8.4 % UP (100 ms regime 8.0 / 84.2 / 7.7 %); the
  daily FLAT share spans 61–99 % (q05–q95).
- **Evidence (decision 18, ADR 0003 A1–A4):** the `label_report` stage, train days only, covers
  5 s, 10 s, 30 s, 1, 2, 5, 10 and 15 min, candidate thresholds 0–20 bps and round-trip cost levels
  of 2, 5, 10 and 20 bps; the threshold is a fixed number in bps. Measured on 12 train days: median
  `|r|` 0.60 bps at 10 s, 2.11 at 1 min, 6.84 at 10 min.
- **Stored:** `cache/labels/<key>/date=D/y.npy` (int8: DOWN 0, FLAT 1, UP 2, none −1) and one
  `meta.json`, apart from the feature cache. `hft run` runs
  `features → feature_report → label_report → labels`.
- The horizon and the threshold stay fixed through the ablation; they may be revisited with the
  selected configuration afterwards (ADR 0002 C4).

Kept from the original: three classes by a threshold on the forward return.

## 6. Splits (phases 4–5)

- By date, in time order (**decided 2026-12-08**):

  | Part | Dates | Days |
  |---|---|---|
  | warm-up | 2025-05-01 – 05-05 | 5 |
  | train | 2025-05-06 – 2026-07-31 | 452 (135 in the 100 ms regime) |
  | embargo | 2026-08-01 | 1 |
  | val | 2026-08-02 – 09-30 | 60 |
  | embargo | 2026-10-01 | 1 |
  | test | 2026-10-02 – 12-04 | 64 |

  Nothing from 2026-08-01 on is used for training. 60 val days allow repeated paired per-day
  comparisons; 64 test days give a daily mean ± std and a daily Sharpe.
- **Design (required):** train contains both publication regimes; val and test lie in the 100 ms
  regime (from 2026-03-19), the conditions a result is claimed for.
- Full-period diagnostics may describe the data. Every data-derived modelling choice comes from train
  and is judged on val (`.claude/rules/data-separation.md`).
- **Proposed experiment R1:**
  - train on both regimes (452 days) against the 100 ms regime only (2026-03-20 – 07-31, 134 days),
    with the same val days;
  - it shows whether the older data helps or shifts the distribution harmfully;
  - an optional third arm uses both regimes with the same number of training days as the
    100 ms-only arm, so that less data is not mistaken for a regime effect.
- An embargo between neighbouring splits, at least window + horizon + stride long, so that no sample
  sees into the next split.
- train: fitting. val: early stopping, model selection, tuning of thresholds and cut-offs.
  test: opened once at the end by `hft eval --final`; no other code path can read it.

## 7. Samples (built, phase 5)

**One sample** consists of:
- input: the last `W = 1500` grid points before and including `t`, i.e. 5 minutes of history: a
  1500 × 40 level block (**decided**) and, if configured, a 1500 × K auxiliary block (section 4.2).
  The paper uses `W` = 100 (20 s); the developer chose the 5-minute window for the whole ablation
  on 2026-12-14 (decision 20, ADR 0002 A20). A coarser grid and a multi-scale second input are
  dropped;
- target: the label at `t` (section 5);
- the timestamp `t`, which travels with the prediction.

**Valid sample:** the window `[t − 5 min, t]` (`W` = 1500) and the horizon `[t, t + H]` lie in one
block. Example with H = 10 min: a sample at 12:05:00 needs continuous data from 12:00:00 to
12:15:00. A 5 s outage at 12:10:00 removes it, because its label would span a period with unknown
prices.
Windows and horizons also stay inside one UTC day (**decided**, decision 6): the loss is
(window + horizon) / 1 day, about 0.7 % for 20 s + 10 min and about 1 % for 5 min + 10 min, and one
day's statistics apply to the whole sample.

**Decision points and stride.** Any valid grid point can be a decision point `t`. The stride says
which of them become samples:

- **Training.** Neighbouring decision points share 99 of their 100 input rows and almost all of their
  horizon, so they are nearly the same sample. Training on every one costs 5× the time for little new
  information. With `stride = 5` (**decided**) a training epoch (one pass over the training samples)
  uses every 5th point, i.e. one per second. Kept from the original: index-based windows with a stride.
  **Decided (decision 19, ADR 0003 A3):** a new offset in each epoch (offset 0–4, the grid points
  that many 200 ms steps after each whole second); the offsets of each cycle of five epochs are a
  seeded permutation, so every cycle uses every grid point exactly once and none is skipped
  systematically (ADR 0005 A2).
- **Evaluation and backtest (decided, decision 19):** `stride = 1`, a decision every 200 ms, as a live system
  would make. There is no "relevant point" to miss: the model is asked at every point.
- Train samples are shuffled with a seed, within chunks of at most 64 days (ADR 0005 A8): each
  epoch permutes the train days, splits them into 8 even chunks (452 days: 4 × 57, 4 × 56), reads a
  chunk's days into RAM and shuffles their points; a global shuffle over memory-mapped files was
  disk-bound (5.3 hours per epoch of the data path). Val and test stay in time order and are read
  from the memory-mapped files. Loading a chunk computes every row's normalised input once, so a
  batch only copies its windows (ADR 0005 A10). Training batches are prepared on CPU threads that
  share the chunk, in order, so the batches do not depend on the thread count (ADR 0005 A9).
- **Built in phase 5** (`hft.datasets.windows.WindowDataset`, ADR 0005): the representation and the
  z-score are applied to each row by one function, independent of the window (A10); a batch holds
  the level block, the auxiliary block, the labels and the decision times. The input configuration is the `dataset` config section.

## 8. Models (phase 6)

There are **five separate predictors**. Only DeepLOB is a neural network. The other four are
deliberately trivial reference predictors (baselines); they are not part of DeepLOB. All five
answer with the same `Forecast` (`hft.models.base`), get exactly the
same samples, and are scored with exactly the same metrics.

| Predictor | How it predicts | What "fitting" means | What beating it shows |
|---|---|---|---|
| `majority` | always the most frequent class in train | count the classes | the model is better than ignoring the input |
| `stratified` | random class drawn with train's class frequencies (seeded) | count the classes | the model is better than chance at the right base rates |
| `persistence` | the direction of the return over the previous `H` | nothing | the model knows more than "the recent move continues" |
| `imbalance_l1` | level-1 imbalance above / below two cut-offs | choose the cut-offs on val | the model knows more than the single best-known order book signal |
| **DeepLOB** | the paper's architecture (decision 25): three convolution blocks, each a spatial convolution (1×2 stride 1×2, 1×2 stride 1×2, 1×10) followed by two temporal 4×1 convolutions, then Inception and an LSTM (64) → 3 classes; float32 on MPS or CPU; optional auxiliary input before the LSTM (below) | gradient descent on train | the result of the thesis |

Why the baselines matter: 83 % of the train labels are FLAT, so `majority` scores 83 % accuracy
without looking at the data; accuracy is therefore meaningless here, and the selection metric is
directional F1. A model that does not beat
`persistence` and `imbalance_l1` on val has no result worth reporting.

**Auxiliary input (required).** The level block goes through the convolutions and Inception
unchanged. The auxiliary block bypasses them, because the 1×2 and 1×10 convolutions only make sense
on the level layout. It is concatenated with the Inception output at each time step, before the LSTM:

```
level block (W × 40) → CNN → Inception → (W × C) ─┐
                                                  ├─ concat (W × (C + K)) → LSTM → 3 classes
auxiliary block (W × K) ──────────────────────────┘
```

- **Alignment:** row `j` of the auxiliary block belongs to the same grid point as row `j` of the level
  block. The convolution and Inception stack must keep the time length at `W`, which a test asserts.
  The paper's 4×1 temporal convolutions with "same" padding keep it too. Their padding mixes
  neighbouring steps, but only steps inside the window, so nothing after `t` is seen.
- With `K = 0` the network is exactly the original. With `K > 0` only the LSTM input width grows: by
  `4 × 64 × K` weights (1,536 for the maximum `K = 6`), which is recorded with each run.
- One configured implementation, not one copy per experiment.

**Reference architecture (decided, decision 25; ADR 0002 A15).** The check against the paper on
2026-12-08 confirmed that the original code has none of the paper's six temporal 4×1 convolutions
(two after each spatial convolution). They are restored, with zero padding that keeps the time length
at 100. Without them the old model saw each time step's book on its own until the Inception module.

The code also differs in two further places:
- 32 filters instead of the paper's 16;
- a four-branch 32-channel Inception instead of the paper's three branches of 32 filters.

The paper is followed there too (**decided**, decision 25a). The architecture is fixed before E0 and
does not change during the experiments.

Kept from the original: the 1×2 / 1×2 / 1×10 spatial structure, Inception, LSTM (64) and the 3-class
head. Open: real dropout on the LSTM (decision 9).

## 9. Training (phase 7)

AdamW (lr 1e-3, weight decay 1e-4), batch 1,024 (decision 10), float32; early stopping on a val
metric; a checkpoint every epoch and for the best epoch; resumable; seed from config, so the same seed
gives the same result; per-epoch train and val metrics in the run record.

Kept from the original: AdamW and its values, early stopping, checkpoint on improvement.

### 9.1 Experiments: controlled ablation (required framework; experiments proposed)

The aim is not a bigger model but an input representation from which the same DeepLOB learns better.
One change per step, so that every difference can be attributed:

| Exp. | Price | Volume | Auxiliary | Compared with |
|---|---|---|---|---|
| E0 | `raw` | `raw` | none | baselines (the paper's input) |
| E1 | `ticks` | `raw` | none | E0 |
| E2 | `bps` | `raw` | none | E0, E1 |
| E3 | best of `ticks` / `bps` | `raw` | `mid_return` | that representation without it |
| E4 | selected | `log1p` | `mid_return` | E3 or the selected reference |
| E5 | selected | `log1p` | + `obi_l1`, `obi_l10` | E4 |
| E6 | selected | `log1p` | + `net_ofi` | E5 |
| E7 | selected | `log1p` | + `absolute_ofi_sum` | E6 |
| E8 | selected | `log1p` | + `net_ofi_deep` | E7 |

`update_count` and `book_age_ms` are never added: they are diagnostics only (decision 21). The
former E8 and E9 (those two columns) stay dropped; the number E8 is reused (ADR 0002 C2).

- "raw" means before the causal z-score; every variant is z-scored the same way.
- E3 tests `mid_return` on the better relative representation even if `raw` wins E0–E2, because that
  is where its information is missing.
- A feature that does not improve on its reference on val is **not carried forward**.
- The sequence is a framework, not an obligation to run every step.
- The final set is checked by removal: each kept feature is dropped once, because adding features in
  sequence can miss interactions.
- Held equal across experiments:
  - architecture (decision 25);
  - splits, horizon, threshold, window (set before E0 from the phase-6 timing), strides and
    normalisation;
  - optimizer, learning rate, batch size, early stopping and training budget;
  - seeds and metrics.

  Any deviation is recorded with the run.
- **Protocol (decided, decision 24; ADR 0002 A14):**
  - **Selection metric:** directional F1 on val (the mean of UP and DOWN F1). Log-loss, macro F1, MCC
    and the backtest are reported next to it.
  - **"Improves":** for each day, the metric is averaged over the seeds. The paired per-day difference
    against the reference must have a block-bootstrap confidence interval over days whose lower bound
    exceeds a margin. The margin, the confidence level and the block length are open values.
  - **Seeds:** 5 per configuration.
  - **Horizon and threshold:** 10 minutes and 20 bps from the phase-4 gate (ADR 0003 A6), fixed
    through the ablation.
  - **"Selected" for E4+:** the best of E0–E3. Optional E3b (`raw` + `mid_return`) if `raw` wins
    E0–E2.
  - **Scale:** about 65 training runs in all (the former E8 and E9 dropped; the new E8 = E7 +
    `net_ofi_deep`, ADR 0002 C2). The time per run is measured first, and the developer starts the
    long runs.
- **Caveat:** about ten sequential choices on one val split make the winner's val score optimistic.
  Every experiment is reported, and only the frozen final configuration is scored on test.

## 10. Evaluation (phase 7)

- Every prediction carries `ts`, the true label, the predicted label and the class probabilities.
  Predictions are matched to prices by timestamp, never by position.
- Per split and per day (then mean ± std over days): class distribution, confusion matrix, per-class
  precision / recall / F1, macro F1, directional F1 (mean of UP and DOWN F1), MCC, log-loss.
  Accuracy is not a criterion: FLAT is 83 % of the train labels.
- Calibration (decision 27, ADR 0002 A21): per split and per class, a reliability table (count, mean
  predicted probability and observed frequency per bin) and the expected calibration error, also per
  regime where a split contains both; reported next to log-loss, not a selection metric.
- All five predictors in the same table, and one DeepLOB row per experiment.
- Per publication regime (before / after 2026-03-19) where a split contains both.
- Samples overlap, so the number of samples says nothing about significance. The spread across days
  shows stability, but it is not a test. A comparison of two models uses **paired per-day
  differences** on the same samples, with a method that allows for dependence between days (for
  example a block bootstrap over days). The method and its parameters are part of decision 24.
- Several seeds per experiment where the budget allows, to separate a real gain from training noise.
- Determinism: seeds fix the CPU results. MPS is not fully deterministic; the run record says which
  device ran.

Kept from the original: the metric set, the confusion matrix, the prediction export.

## 11. Backtest (phase 8)

- Rule: enter after N consecutive equal signals (N in config).
- A signal at `t` executes on the first book state after `t + latency`; buys at the ask, sells at the
  bid, a fee on every side. No end-of-day close: the market trades around the clock.
- Reported: gross and net P&L, number of trades, turnover, average holding time, max drawdown, Sharpe
  on daily net returns, and buy-and-hold over the same period. A strategy profitable only gross is
  reported as unprofitable.
- Sanity check: shuffled predictions must land near the cost line.
- Fee decided: Bybit spot taker, 0.1 % per side, 20 bps a round trip; the spread is paid by filling
  at the ask and the bid, not added (ADR 0003 A5).
- Open: latency, sizing, streak length (decision 11); short selling on spot requires margin.
- Later: a confidence cut-off for trading, only if calibration shows usable probabilities
  (ADR 0002 A21).

Kept from the original: the consecutive-signal entry and exit rule.

## 12. Report and final test (phase 9)

- `hft report --run <id>`: an HTML report built from the run's stored artifacts without recomputation:
  price with signals, rolling average of predictions, metrics next to the baselines, backtest.
- Final test: freeze model and thresholds, commit the config, run `hft eval --final` once, append one
  line to `docs/test-log.md`. No tuning afterwards.

Kept from the original: the two figure types (price with signals, rolling prediction average).

## Across all steps: runs and reproducibility

- Every execution is a run with its own directory: git commit and dirty flag, full config, input day
  identities, seed, environment, per-step status and duration, log, metrics as JSON.
- A step's output is reused when its config, inputs and code are unchanged, and recomputed
  automatically when any of them changes.
- Every value lives in YAML config, none in code.

## The result

For one run: classification metrics for DeepLOB (per input configuration) and the four baselines (per split, per day); the
backtest's net P&L next to buy-and-hold; an HTML report; and a run record from which all of it can be
reproduced. The thesis answer is whether DeepLOB beats the baselines (paired per day, allowing for
dependence between days), with which input representation, and whether that survives costs. A negative answer is a valid result.
