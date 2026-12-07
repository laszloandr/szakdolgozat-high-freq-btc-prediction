# Modelling logic: from order book to result

The whole flow in one place, for a data scientist who sees the project for the first time. It
describes the **target state** (what the refactored pipeline does) and, for each step, what is kept
from the original code. Defects of the original code are not repeated here (`known-defects.md`).

Status markers: **decided** (value or rule fixed by the developer), **open** (a developer decision is
still needed), **proposed** (a suggestion that is not part of the plan until the developer accepts it).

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

## 2. Data quality and continuity (built in phase 2; block ids in phase 3)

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

## 3. One time grid: 200 ms (phase 3, decided)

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
  It is not "drop every second row": rows are irregular, and the rule picks by time.
- In the 200 ms period roughly every message becomes one grid point. If Bybit skipped an interval
  (book unchanged), the grid point repeats the last state; that is the true state, not an estimate.
- **Why `ts ≤ g` is causal:** at 12:00:00.4 a trader can only know messages published by
  12:00:00.4. Taking the message of 12:00:00.502 would use information from the future.
- Grid points inside a gap (> 2 s without a message) get no block (section 2) and are never used.

**Proposed (decision 17): summarise what happens inside each interval.** The end-of-interval state loses
the messages in between (in the 100 ms period, half of them). Two extra values per grid point would
keep that information without breaking the common grid:
- *update count*: number of messages in the interval;
- *order flow imbalance (OFI)* summed over those messages: how much size was added or removed at the
  best bid minus the same at the best ask (Cont, Kukanov and Stoikov 2014). Positive means buy
  pressure.
Caveat: before 2026-03-19 an interval holds at most about one message, after it about two, so these
values are not fully comparable across the switch. That must be measured before they are used.

## 4. Features and causal normalisation (phase 3)

### 4.1 `lob_zscore` (planned; the DeepLOB paper's input)

- 40 values per grid point: 10 levels × (ask price, ask size, bid price, bid size), ordered per level
  `[ask_p, ask_s, bid_p, bid_s]` (**decided**, decision 8).
- Every value, prices and sizes alike, is z-scored: `(x − mean) / std`.
- The mean and std used for day D come from the grid points of days D−5 … D−1 only (`k = 5`,
  **decided**). They are fixed for the whole of day D and move forward one day at a time.
- The first 5 days (2025-05-01 … 05-05) are warm-up: they provide statistics, never samples.
- Stored per day: `X` (float32 features), `ts`, the **raw** mid in Float64 (for labels), block id.
- Open: one mean/std per column or one per kind (prices, sizes) (`norm_scope`, decision 14); the
  floor on std (`sigma_floor`, decision 15).

Kept from the original: pooled statistics from the previous `k` days, `k = 5`.

### 4.2 `lob_relative` (proposed, decision 16)

This addresses **what the numbers mean**, not how far back the statistics reach. With raw prices,
`lob_zscore` hides the book's shape:

- BTC at 60,000 $, 5-day mean 61,000 $, std 2,000 $ → z = −0.5.
- `ask_0` = 60,000.1 $ → z = −0.49995; `ask_9` = 60,005.0 $ → z = −0.4975.
- All 20 prices are about −0.5 and differ only in the 4th–5th decimal. One tick (0.1 $) is about
  0.00005. The network mostly sees "where BTC is compared with the last 5 days", which says little
  about the next 30 s. The 10 levels span 47–62 ticks on the measured days.

`lob_relative` describes the same book in units where the shape is visible:
- each price as its distance from the mid in ticks: `ask_3 − mid = 4.2 $ = 42 ticks`;
- each size as `log(1 + size)` (top-level size median ≈ 1.2 BTC, level 9 ≈ 0.013 BTC, with a long
  tail);
- the mid's log return per grid step;
- imbalance `(bid size − ask size) / (bid size + ask size)` at level 1 and summed over levels;
- the OFI and update count from section 3, if accepted.

These quantities are stable from day to day, so the same 5-day z-score is applied to them and the
choice "per day or continuously rolling" stops mattering much. The proposal keeps `lob_zscore` as the
paper's version and adds `lob_relative` as a second feature set; DeepLOB is trained on each with
everything else equal, and the comparison of the two is itself a result. Because `lob_relative` has
columns that are not book levels, those bypass DeepLOB's level convolutions and join before the LSTM
(phase 6).

Not used yet: trades. Traded volume and the aggressor side are among the strongest short-term
signals, but the order book archive has none; a trades source is decision 12.

## 5. Label (phase 4)

For each decision time `t`:

```
r = mid(t + H) / mid(t) − 1          raw Float64 mid, never features
UP if r > +threshold, DOWN if r < −threshold, FLAT otherwise
```

- Example: mid(12:00:00) = 60,000.00, H = 30 s, mid(12:00:30) = 60,003.00 → r = +0.5 bps
  (1 bps = 0.01 %). Threshold 0.3 bps → UP; threshold 1 bps → FLAT.
- No label if `t + H` falls outside `t`'s block (gap, segment change, end of day).
- `H` and the threshold are **open**. They are set by the developer from evidence measured on train
  days only: the distribution of `|r|`, the class balance per candidate threshold, and costs in the
  same unit.
- Measured scale (sample days): median `|r|` 0.5–2.1 bps at 10 s, 1.9–5.6 bps at 60 s; spread about
  0.01 bps; trading fees are typically of the order of 10 bps per side (exact value: decision 11).
  **Proposed (decision 18):** candidate horizons from 5 s up to 15 min, because short horizons move
  less than the fee.

Kept from the original: three classes by a threshold on the forward return.

## 6. Splits (phases 4–5)

- By date, in time order: warm-up → train → val → test. Dates are **open**.
- An embargo between neighbouring splits, at least window + horizon + stride long, so that no sample
  sees into the next split.
- train: fitting. val: early stopping, model selection, tuning of thresholds and cut-offs.
  test: opened once at the end by `hft eval --final`; no other code path can read it.

## 7. Samples (phase 5)

**One sample** consists of:
- input: the last `W = 100` grid points before and including `t`, i.e. 20 s of history, a 100 × 40
  matrix (**decided**). 100 is the paper's value, not a measured one; other lengths and a coarse
  second input covering several minutes are compared on val later (**proposed**, decision 20);
- target: the label at `t` (section 5);
- the timestamp `t`, which travels with the prediction.

**Valid sample:** the window `[t − 20 s, t]` and the horizon `[t, t + H]` lie in one block. Example
with H = 30 s: a sample at 12:00:20 needs continuous data from 12:00:00 to 12:00:50. A 5 s outage at
12:00:35 removes it, because its label would span a period with unknown prices.

**Decision points and stride.** Any valid grid point can be a decision point `t`. The stride says
which of them become samples:

- **Training.** Neighbouring decision points share 99 of their 100 input rows and almost all of their
  horizon, so they are nearly the same sample. Training on every one costs 5× the time for little new
  information. With `stride = 5` (**decided**) a training epoch (one pass over the training samples)
  uses every 5th point, i.e. one per second. Kept from the original: index-based windows with a stride.
  **Proposed (decision 19):** a new random offset in each epoch (offset 0–4), so that over several epochs every grid
  point serves as a decision point and none is skipped systematically.
- **Evaluation and backtest (proposed, decision 19):** `stride = 1`, a decision every 200 ms, as a live system
  would make. There is no "relevant point" to miss: the model is asked at every point.
- Train samples are shuffled with a seed; val and test stay in time order. Data is read from per-day
  memory-mapped files and never loaded whole.

## 8. Models (phase 6)

There are **five separate predictors**. Only DeepLOB is a neural network. The other four are
deliberately trivial reference predictors (baselines); they are not part of DeepLOB. All five
implement the same interface (`Forecaster`: fit, predict probabilities, save, load), get exactly the
same samples, and are scored with exactly the same metrics.

| Predictor | How it predicts | What "fitting" means | What beating it shows |
|---|---|---|---|
| `majority` | always the most frequent class in train | count the classes | the model is better than ignoring the input |
| `stratified` | random class drawn with train's class frequencies (seeded) | count the classes | the model is better than chance at the right base rates |
| `persistence` | the direction of the return over the previous `H` | nothing | the model knows more than "the recent move continues" |
| `imbalance_l1` | level-1 imbalance above / below two cut-offs | choose the cut-offs on val | the model knows more than the single best-known order book signal |
| **DeepLOB** | CNN (1×2, 1×2, 1×10 convolutions) → Inception (32 channels) → LSTM (64) → 3 classes; float32 on MPS or CPU | gradient descent on train | the result of the thesis |

Why the baselines matter: if 70 % of the samples are FLAT, `majority` scores 70 % accuracy without
looking at the data, so a DeepLOB at 71 % has learned almost nothing. A model that does not beat
`persistence` and `imbalance_l1` on val has no result worth reporting.

Kept from the original: DeepLOB's layer structure and Inception channel ratios (in config).
Open: real dropout on the LSTM (decision 9). To check in phase 6: the paper's temporal (4×1)
convolutions, which the original code does not have.

## 9. Training (phase 7)

AdamW (lr 1e-3, weight decay 1e-4), batch 1,024 (decision 10), float32; early stopping on a val
metric; a checkpoint every epoch and for the best epoch; resumable; seed from config, so the same seed
gives the same result; per-epoch train and val metrics in the run record.

Kept from the original: AdamW and its values, early stopping, checkpoint on improvement.

## 10. Evaluation (phase 7)

- Every prediction carries `ts`, the true label, the predicted label and the class probabilities.
  Predictions are matched to prices by timestamp, never by position.
- Per split and per day (then mean ± std over days): class distribution, confusion matrix, per-class
  precision / recall / F1, macro F1, directional F1 (mean of UP and DOWN F1), MCC, log-loss.
- All five predictors in the same table.
- Significance comes from the spread across days, not from the number of samples, because samples
  overlap.

Kept from the original: the metric set, the confusion matrix, the prediction export.

## 11. Backtest (phase 8)

- Rule: enter after N consecutive equal signals (N in config).
- A signal at `t` executes on the first book state after `t + latency`; buys at the ask, sells at the
  bid, a fee on every side. No end-of-day close: the market trades around the clock.
- Reported: gross and net P&L, number of trades, turnover, average holding time, max drawdown, Sharpe
  on daily net returns, and buy-and-hold over the same period. A strategy profitable only gross is
  reported as unprofitable.
- Sanity check: shuffled predictions must land near the cost line.
- Open: fee, latency, sizing (decision 11); short selling on spot requires margin.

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

For one run: classification metrics for DeepLOB and the four baselines (per split, per day); the
backtest's net P&L next to buy-and-hold; an HTML report; and a run record from which all of it can be
reproduced. The thesis answer is whether DeepLOB beats the baselines by more than the day-to-day
spread, and whether that survives costs. A negative answer is a valid result.
