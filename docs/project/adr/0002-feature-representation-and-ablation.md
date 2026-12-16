# ADR 0002: Time grid, causal normalisation, input representations and the ablation framework

- **Status:** partly accepted; first 2026-12-08, last change 2026-12-12.
  - Section A: decided by the developer: items 1–5 on 2026-12-06, item 6 on 2026-12-07, items 7–18
    on 2026-12-08, item 19 on 2026-12-11 (its σ floor on 2026-12-12), items 20 and 21 on 2026-12-12.
  - Section B: the developer's requirements of 2026-12-07.
  - Section C: proposals and notes; C2 and C3 approved by the developer on 2026-12-12, C4 is the
    developer's note of 2026-12-12, C1 (R1) still needs approval.
  - Section D: open values.
  - **2026-12-16 (ADR 0008):** the project moves to the Binance perpetual and second-based data. The
    200 ms grid (A1) is dropped for new work and the ablation is not run on the Bybit data; what
    replaces them is open.
- **Deciders:** the developer (decisions, values and requirements), Claude (evidence, wording and
  proposals).
- **Related:**
  - `implementation-plan.md` §4 (phases 3–7) and §6 (decisions 6–8, 13–27);
  - `modelling-logic.md`, `data-contract.md`, `evaluation-protocol.md`;
  - ADR 0001;
  - known defects D1, D3, D15, D18.

## Context

ADR 0001 stores the Bybit book as one row per message. The rows are irregular in time: Bybit pushes
on a 200 ms grid until 2026-03-19 and on a 100 ms grid from then on, and it skips an interval in which
the book did not change. Before the data reaches DeepLOB, five questions have to be answered:

- which time base the model sees;
- how features are normalised without look-ahead;
- what a price and a size mean in the input;
- whether information between grid points survives the resampling;
- how a change in the input is shown to help.

The original code answered the first two with defects (D1, D3) and never asked the last three.

**Evidence on the stored data.** All 583 days were measured; where only sample days were used, it says
so.

| Quantity | Value |
|---|---|
| Rows per second | about 5 before 2026-03-19, about 9 after (6.2–10.0 per day); 400,552–431,951 rows a day before the switch, 533,265–860,967 after |
| Share of 200 ms intervals with a row | 87.5–99.9 % (sample days) |
| Steps between rows over 2 s | 218, on 90 days (0.24 h in total) |
| Steps between rows over 1 s | 41,269, on 371 days |
| Tick | every stored price on every day is a multiple of 0.1 $, and the smallest step between adjacent levels is 0.1 $ on every day: the tick is 0.1 $ throughout (measured 2026-12-07) |
| Mid range | 41,863 $ (2026-12-04) to 126,193 $ (2025-10-06): a factor of 3. One tick is 0.008–0.024 bps. |
| Span of the 10 levels per side | per-day medians of 25–126 ticks (middle half of the days: 48–68) |
| Spread | almost always one tick, about 0.01 bps |
| Level sizes | level-0 median about 1.2 BTC, level-9 median about 0.013 BTC, long tail (sample days) |

## A. Decided by the developer (2026-12-06 – 2026-12-12; dates per item and in the status)

1. **Time base (decision 13).** One fixed 200 ms grid for every day:
   - grid points at `midnight + n × 200 ms`;
   - the value at grid point `g` is the book after the last row with `ts ≤ g`.

   This is causal, because the row was published by `g`. It is homogeneous across the push-grid
   switch, because the 100 ms data contains every 200 ms state.

   Rejected:
   - per-message rows: a fixed row count would mean a different duration in each regime;
   - a 100 ms grid: about half empty before the switch;
   - keeping only one side of the switch.
2. **Values for phases 3 and 5 (decision 7):**
   - normalisation look-back `k = 5` days;
   - depth 10 levels per side;
   - gap threshold 2 s for windows and horizons;
   - window `W = 100` grid steps (20 s); A20 (2026-12-12) makes `W` a config value with `W` = 1500
     (5 min) as the candidate, set after the phase-6 timing; decided 2026-12-14: `W` = 1500 (A20);
   - training stride 5 (1 s).

   The horizon and the threshold were set at the phase-4 gate: 600 s and 20 bps (ADR 0003 A6).
3. **Level layout (decision 8).** Per level `[ask_p, ask_s, bid_p, bid_s]`, levels 0…9: 40 columns in
   that order. DeepLOB's 1×2 stride-2 convolutions assume this layout: the first pairs price with
   size, the second pairs ask with bid at the same level.
4. **Continuity.** A block is a stretch of rows with no gap over 2 s, no `segment` change and no
   `valid = false` row. A sample's window and its label horizon lie inside one block. Nothing is
   filled across a gap.
5. **Causal normalisation.**
   - Day `D` is z-scored with statistics from the grid points of days `D−5 … D−1` only.
   - The statistics are fixed for the whole day.
   - The first 5 days are warm-up: they provide statistics and never produce samples.
   - The per-day sufficient statistics are merged with the pairwise (Chan) formula.
6. **Normalisation scope (decision 14, 2026-12-07): per kind.** The level block gets one mean/std pair
   for all its price columns and one for all its size columns. A single shift and scale per kind
   keeps the levels in order and the distances between them in proportion. Every auxiliary column
   gets its own pair.
7. **Edge rule (decision 22, 2026-12-08).**
   - A grid point is usable only if the previous grid point is in the same block, so the first grid
     point of every block gets block −1.
   - Its interval may contain the block's first row, whose OFI is undefined, and its mid return would
     need a point from another block.
   - The rule is the same for every feature configuration, so **all experiments see exactly the same
     samples**, which a paired comparison needs. Cost: one point per block, a few hundred in all.
   - Inside a block, an interval without a message is a real observation: Bybit skips an interval
     only when the book did not change. There `update_count = 0`, `net_ofi = absolute_ofi_sum = 0`,
     and `book_age_ms` grows. This is not missing data; points outside a block are never zero-filled.
8. **Zero or near-zero σ (decision 15, 2026-12-08).**
   - Level block (per kind): σ = 0 or a non-finite σ fails the stage. Pooled over 20 columns and 5
     days, only broken data can cause it.
   - Auxiliary columns can legitimately be (nearly) constant. Each enabled one is scaled by
     `max(std, sigma_floor[col])`, with a floor in its own unit, and config validation requires a
     floor for every enabled column.
   - The floors are applied when samples are read (phase 5, `hft.features.normalize.zscore`); each
     day on which a floor binds is recorded in that run's record.
   - The floor values are the developer's. They are set from the phase-3 report on **train days
     only**: per column, the distribution of the 5-day rolling σ (the σ the floor is compared with),
     next to the single-day σ.
9. **Feature storage (decision 23, 2026-12-08).** One representation-independent, un-normalised grid
   cache, written once per day as `.npy` files, read as memmaps:
   - every grid point from the day's first to last `ts`, including points in gaps, so that index `j`
     always means `first + j × 200 ms`;
   - 46 columns:
     - `ts` (int64 ns, the grid point);
     - `block` (int32, −1 = unusable);
     - `ask_{i}_price`, `bid_{i}_price` as int32 ticks (20);
     - `ask_{i}_size`, `bid_{i}_size` as float32 (20);
     - `net_ofi`, `absolute_ofi_sum` (float32);
     - `update_count`, `book_age_ms` (int32).
   - About 188 bytes per point, 81 MB a day, 47 GB for the period.
   - **Amended by A19 (2026-12-12):** plus `net_ofi_deep` (float32): 47 columns, cache schema
     version 2, about 192 bytes per point, about 83 MB a day, about 48 GB (45 GiB) for the period.
   - **Not stored, computed when read:** mid (from the level-0 ticks), `mid_return`, `obi_l1`,
     `obi_l10`, and every price and volume representation. One source of truth, nothing to keep in
     sync.
   - Per-day sufficient statistics for every representation (price `raw`/`ticks`/`bps`, size
     `raw`/`log1p`, each auxiliary column) are computed in one pass over the usable grid points and
     cached as small files. The z-score for day D merges D−5 … D−1.
   - Ticks are exact, because the tick grid is verified. Sizes in float32 lose only digits below the
     float32 model's own precision; strictly lossless int64 micro-BTC would cost about 20 GB more.
   - `.npy` rather than Parquet: training reads random windows from about 450 days (about 37 GB),
     more than the 24 GB of memory. A memmap reads only the touched pages; Parquet would decompress
     whole row groups. Revisit only if the phase-6 throughput measurement shows the disk is the
     bottleneck. (2026-12-13: the phase-5 measurement found shuffled memmap reads disk-bound;
     training now reads chunks of 64 days into RAM, ADR 0005 A8. `.npy` stays: a chunk loads at
     about 3.7 GB/s.)
10. **Naming (2026-12-08).** The sum of absolute per-message OFI is `absolute_ofi_sum`. Level columns
    follow the store's pattern `ask_{i}_price`.
11. **`update_count` counts every message in the interval (2026-12-08)**, including the 22–23 % of
    messages that change only levels below the top 10, measured on two days. It measures observed
    publication activity, as B2 defines it. The phase-3 report also shows the count of messages that
    changed the top 10.
12. **Splits (2026-12-08).**

    | Part | Dates | Days |
    |---|---|---|
    | warm-up | 2025-05-01 – 05-05 | 5 |
    | train | 2025-05-06 – 2026-07-31 | 452; 135 of them in the 100 ms regime |
    | embargo | 2026-08-01 | 1 |
    | val | 2026-08-02 – 09-30 | 60 |
    | embargo | 2026-10-01 | 1 |
    | test | 2026-10-02 – 12-04 | 64 |

    - Train contains both regimes; val and test lie in the 100 ms regime (B11).
    - Nothing from 2026-08-01 on is used for training.
    - Val is large enough for repeated paired per-day comparisons, and test for a daily mean ± std
      and a daily Sharpe.
    - Descriptive only, not a reason for the boundaries: test covers a calmer October and the
      November–December decline (mid down to 41,863 $ on 2026-12-04).
    - The dates go into the split config. Code holds none.
13. **Windows and horizons inside one UTC day (decision 6, 2026-12-08).**
    - A sample's window and its label horizon never cross midnight.
    - Midnight is not continuous anyway: there is a hole of up to 3 s before the opening snapshot,
      and `segment` restarts.
    - One day's normalisation statistics apply to the whole sample, and splits and embargoes are whole
      days.
    - Cost: (window + horizon) / 1 day of the samples, about 0.09 % for 20 s + 60 s and about 1 % for
      20 s + 15 min.
14. **Ablation protocol (decision 24, 2026-12-08).**
    - **Selection metric:** directional F1 on val, the mean of the UP and DOWN F1. Log-loss, macro F1,
      MCC, per-class scores and the backtest are reported next to it.
    - **Retention rule:** a setting is kept if the paired per-day difference of the selection metric
      against its reference, on the same val samples, has a block-bootstrap confidence interval (over
      days) whose lower bound is above a margin. For each configuration and day, the metric is first
      averaged over the seeds.
    - **Seeds:** 5 per configuration, a fixed list in config. The seed-to-seed spread is reported.
    - **Primary horizon:** one, set by the developer at the phase-4 gate from train evidence:
      600 s, with threshold 20 bps (ADR 0003 A6).
    - **"Selected representation" for E4+:** the best of E0–E3 by the selection metric. Optional E3b
      (`raw` + `mid_return`) if `raw` wins E0–E2.
    - **Still open (values):** the margin, the confidence level and the bootstrap block length.
      Deferred by the developer: the plan for E0 asks for them before any ablation run.
    - **Budget:** 5 seeds × up to 10 experiments, plus removal checks and the R1 arms, is roughly
      70 training runs; with E8 and E9 dropped (A16) about 60; with the new E8 (`net_ofi_deep`, C2,
      approved 2026-12-12) about 65. The time per run is measured in phase 6, before E0 (the
      window timing of A20). The developer starts the long runs.
15. **Reference architecture (decision 25, 2026-12-08): the paper's temporal 4×1 convolutions are
    restored.** The developer decided this after the check below, before E0, and it stays fixed
    through the ablation.

    Checked on 2026-12-08: the paper text (Zhang, Zohren and Roberts 2019, arXiv 1808.03668, §IV.B,
    Figs. 3–4, §V.A) against the code at `490027e` (`deeplob_optimized.py:112–202`).

    | Part | Paper | Code at `490027e` |
    |---|---|---|
    | Conv block 1 | 1×2@16, stride 1×2; 4×1@16; 4×1@16 | 1×2@32, stride 1×2 |
    | Conv block 2 | 1×2@16, stride 1×2; 4×1@16; 4×1@16 | 1×2@32, stride 1×2 |
    | Conv block 3 | 1×10@16; 4×1@16; 4×1@16 | 1×10@32 |
    | Padding, activation | zero padding, so the time length stays 100; Leaky ReLU, slope 0.01 | Leaky ReLU 0.01; no temporal convolution at all |
    | Inception | three branches, every convolution 32 filters: 1×1 → 3×1; 1×1 → 5×1; 3×1 max-pool (stride 1) → 1×1; concatenated. 96 channels, derived from Fig. 4, not stated in words | four branches totalling 32 channels in the ratio 0.2/0.4/0.3/0.1, with an extra plain 1×1 branch and half-width bottlenecks |
    | LSTM | 64 units | 64 units, one layer; `dropout=0.1` has no effect on a one-layer LSTM (decision 9) |
    | Output | softmax over 3 classes | linear head with cross-entropy (equivalent) |
    | Training (not architecture) | Adam, learning rate 0.01, ε = 1, batch 32; stops after 20 epochs without improvement in val accuracy | AdamW 1e-3, weight decay 1e-4, batch 1,024 (decision 10) |

    - **Confirmed:** the six 4×1 temporal convolutions are missing from the code. They are restored
      with zero padding that keeps the time length (Keras-style "same"), which also keeps the
      auxiliary-block alignment of B7. The padding mixes neighbouring steps inside the window only, so
      nothing after `t` enters.
    - **The paper is followed in the other two differences as well (decision 25a, 2026-12-08):**
      16 filters in the convolution blocks instead of 32, and the paper's three-branch Inception@32
      (96 channels) instead of the code's four-branch 32-channel module. The code's Inception ratios
      are dropped rather than moved to config (an exception to refactor rule 5, decided by the
      developer).
    - Training settings are not part of this decision. They follow decisions 9 and 10, still open
      and set before E0, and are held fixed across the ablation. The paper's values are recorded here for reference only.

16. **`update_count` and `book_age_ms` are diagnostics, not model inputs (2026-12-08).** They stay in
    the cache and the feature report for data exploration (publication density, staleness).
    - Evidence from the full-period run, train days only:
      - in the 200 ms regime `update_count` is almost constant (mean 0.995, rolling σ down to 0.017);
      - `book_age_ms` mostly reflects Bybit's push phase (per-day medians of 84, 170, 171, 31, 11 ms,
        jumping at restarts);
      - both encode the publication regime: on the switch day the normalised `update_count` shifts
        by +7.4σ, decaying to 0 over five days.
    - The model's auxiliary columns are therefore `mid_return`, `obi_l1`, `obi_l10`, `net_ofi` and
      `absolute_ofi_sum` (K ≤ 5). The former E8 and E9 are dropped. Extended by A19 (2026-12-11):
      plus `net_ofi_deep`, K ≤ 6; the ablation ends at the new E8 (C2).
    - This narrows B4 and B7: the two columns are still computed, but never as model inputs.
17. **Decision 21, regime handling (2026-12-08): no special handling.**
    - The switch is a Bybit service restart at 2026-03-19 06:59:30.958 UTC: a 6 s gap and a new
      segment, so no grid interval spans it.
    - On train days around the switch, the five model auxiliary columns and the level block show no
      shift beyond ordinary day-to-day variation:
      - the normalised mean shift is within ±0.07σ for `mid_return`, both OBIs, `net_ofi`, ticks
        and `log1p` sizes, and within ±0.37σ for `absolute_ofi_sum`, the same range as on ordinary
        days;
      - σ ratios of 0.6–1.7 also occur well after the switch.
    - So the days 2026-03-19 … 03-23 are not made warm-up again, and nothing is rescaled. The
      developer first chose both on 2026-12-08, then withdrew them once `update_count` and
      `book_age_ms` were removed from the model inputs (A16).
    - This check predates `net_ofi_deep` (A19). The same check for it (2026-12-12, train days, per-day
      statistics of the feature cache `c47f27…`): on 2026-03-17 … 03-23 its normalised mean shift is
      within ±0.01σ (ordinary train days q01–q99: −0.01 … +0.02σ) and its σ ratio is 0.59–1.76
      (ordinary days 0.36–2.29). No shift beyond ordinary day-to-day variation, so A17's conclusion
      holds for it too. The same computation reproduces the values above for `net_ofi` and
      `absolute_ofi_sum`.
18. **σ floor values (decision 15, 2026-12-08): half the train minimum.**
    - For each model auxiliary column, the floor is **0.5 ×** the smallest 5-day rolling σ of that
      column on train days.
    - It is computed once from the feature report and written into config as a number per column
      in phase 5.
    - It is applied as `max(σ, floor)`, not added, so it never binds on train. On val and test it
      binds only when the rolling σ falls below half the smallest train value. Even then the
      denominator stays at least half the train minimum, so a z-score is at most twice what the train
      minimum itself would give.
    - On the full-period run (train days) this gives `mid_return` 5.6·10⁻⁶, `obi_l1` 0.250, `obi_l10` 0.176, `net_ofi` 0.088 BTC and `absolute_ofi_sum` 0.078 BTC; `net_ofi_deep` 0.179 BTC (A19, 2026-12-12).
    - The developer first considered the train minimum itself and chose half, so that genuinely calm
      periods are still scaled by their own σ.
19. **Deep OFI (decision 26, 2026-12-11): one scalar auxiliary column, `net_ofi_deep`.**
    - **Why.** No existing auxiliary column sees an imbalance that builds below the best level while
      the best level stays put. Measured on two train days, 2025-06-16 and 2026-06-01, from the
      feature cache of run `20261208T172304Z-d5cf15`:
      - `mid_return`, `obi_l1`, `net_ofi` and `absolute_ofi_sum` use level 0 only;
      - level 0 holds a median 70–73 % of the 10-level resting size, so `obi_l10` is nearly
        `obi_l1`: correlation 0.95 on both days;
      - the imbalance of levels 1–9 alone correlates only 0.63 and 0.38 with `obi_l1`, so the
        deeper book does carry separate information;
      - in 31–38 % of 200 ms steps level 0's prices and sizes are unchanged, and in 40–43 % of those
        steps levels 1–9 change;
      - level 9 lies a median 53–55 ticks from the mid (about 5 USD, 0.5–0.7 bps).
      The level block (100 × 40) holds all 10 levels, so the network could in principle learn this
      itself. The column tests whether an explicit flow summary helps beyond that.
    - **Definition.** For every pair of consecutive messages in the same block and every level
      `k = 1 … 9` (level 0, the best bid and ask, excluded), apply the Cont–Kukanov–Stoikov rules of
      `data-contract.md` to level `k`'s prices and sizes exactly as `net_ofi` does to level 0:
      `e_k[n] = e_bid,k[n] + e_ask,k[n]`. The per-message value is the unweighted sum
      `OFI_deep[n] = Σ_{k=1..9} e_k[n]`, in float64.
    - **Aggregation.** Per grid interval `(g − 200 ms, g]`, `net_ofi_deep` is the sum of
      `OFI_deep[n]` over the interval's messages, with the rules of `net_ofi`: no value across a
      block boundary, NaN at unusable points and at a block's first point (edge rule, decision 22), 0
      for an interval without a message inside a block.
    - **Storage.** One more float32 column in the grid cache, `net_ofi_deep.npy`: 47 columns, about
      192 bytes per point, about 1 GB more for the period. The feature cache key changes, so the
      `features` stage is rebuilt once.
    - **Normalisation.** Like every auxiliary column: its own causal z-score pair from D−5 … D−1
      (A6), with a σ floor by the A18 rule (0.5 × the smallest 5-day rolling σ on train).
      **Decided 2026-12-12: 0.179 BTC.** From run `20261212T112445Z-dbe5fb` (train days only,
      452 days), reproduced by run `20261212T120755Z-0554c0`: the smallest 5-day rolling σ is 0.357 BTC (2026-01-20); median 0.645, q05 0.481.
    - **Model inputs.** `MODEL_AUX` gains `net_ofi_deep`: K ≤ 6. It enters the ablation as one
      experiment (C2, approved 2026-12-12).
    - **Known properties of the rank-based definition** (as in Xu, Gould and Howison, 2019):
      - **Re-indexing.** When a best price moves, every deeper rank shifts. Level `k` then compares
        two different price levels, and the CKS price-move branches count the whole rank's size. For
        example, when the best bid is taken out, each bid rank `k` drops in price, so the bid side
        adds `−Σ_{k=1..9} q_bid,k` of the previous book. A top-of-book move therefore gives a large
        `net_ofi_deep` of the same sign as `net_ofi`. On the two days above, 6.9 % and 8.2 % of 200 ms
        steps contain a best-price move.
      - **Truncation.** A new price level inside the top 10 pushes the old level 9 out of view; the
        rank-9 comparison counts that as a removal of its size.

      Both are part of the definition the developer chose. The feature report shows how much they
      weigh (C3, approved 2026-12-12).
    - **Rejected by the developer:** further OBI variants (deep-only OBI, distance-weighted OBI,
      depth-weighted microprice) and the vector-valued multi-level OFI (one column per level). A
      vector costs about 1 GB per level and one experiment per column choice; the larger LSTM input
      itself would be negligible, because the auxiliary block bypasses the convolutions (B7).

20. **Window length (decision 20, 2026-12-12): a 5-minute window is the candidate; timing decides.
    Decided 2026-12-14: `W` = 1500 (below).**
    - **Why.** With a horizon of several minutes, 20 s of history may say little about where the
      price goes. Of the ways to show the model more history (a longer window on the 200 ms grid, a
      coarser grid, a coarse second branch, summary columns), the developer keeps only the first.
    - **Plan.**
      - The window length `W` becomes a config value in phase 5; the dataset design
        (`data-contract.md`) already requires the
        whole window `j − W + 1 … j` inside one block and one UTC day.
      - In phase 6, before E0, the training time is measured with `W` = 100 (20 s) and `W` = 1500
        (5 min) on the same days, device and batch size.
      - The developer then sets the window for the whole ablation; it stays fixed through it (B8).
    - **Measured on train days (2026-12-12, feature cache of run `20261212T120755Z-0554c0`):**
      the share of usable grid points with a full window is 99.97 % at `W` = 100 and 99.56 % at
      `W` = 1500 (200 ms regime 99.62 %, 100 ms regime 99.44 %). The worst day, 2026-04-26, keeps
      99.59 % and 94.34 %.
    - **Consequences of `W` = 1500.**
      - E0 is no longer the paper's input (100 × 40) but the paper's network on a 1500 × 40 window;
        the results are reported as such.
      - The LSTM runs over about 15 times as many steps, so a run may take about 15 times as long;
        the phase-6 measurement replaces this estimate.
      - The embargo check (phase 5) must cover window + horizon + stride; one embargo day does.
    - **Rejected by the developer:** a coarser grid for a longer window, a multi-scale second
      branch, and summary columns of the longer past.
    - **Decided by the developer on 2026-12-14: `W` = 1500 (5 minutes) for the ablation.** Taken
      before the phase-6 timing, once the data path no longer limited it: with every row of a chunk
      normalised once (ADR 0005 A10), an epoch's data path at `W` = 1500 takes about 15 minutes on
      one thread and 5.5 on four. The phase-6 timing still measures the time per run at
      `W` = 1500, for the ablation's budget and for decision 32; whether it also times `W` = 100 is
      settled in the phase-6 plan. The real config holds `W` = 1500 (it held 100 since ADR 0005
      A3). The code keeps working for any `W`.
    - **Open again since 2026-12-15 (developer, ADR 0006):** a training run at `W` = 1500 costs about
      13 times one at `W` = 100, so a pilot compares both lookbacks first. It also tests a 3 s spacing
      of the rows, which this item had rejected; nothing of it is adopted before the result.

21. **Calibration of the predicted probabilities (decision 27, 2026-12-12): reported for every
    evaluated model.**
    - **Why.** Every prediction carries its three class probabilities (`Predictions.proba`), and the
      developer wants to read them as the model's confidence per decision. A network's softmax output
      is often over-confident: among the points it gives `P(UP) = 0.65`, far fewer than 65 % may be
      UP. Only a calibration check says how far the numbers can be taken literally.
    - **What (phase 7, `eval/metrics.py` and the report):** per split evaluated (val; test only in
      the final evaluation), for each class:
      - a reliability table: the predictions binned by their probability for that class, with per
        bin the count, the mean predicted probability and the observed frequency of the class;
      - the expected calibration error (the count-weighted mean gap between the two);
      - the same per publication regime where a split contains both.

      The bins are fixed when phase 7 is planned (for example 10 equal-width bins).
    - **Status:** reported next to log-loss; **not** a selection metric of the ablation (A14 is
      unchanged).
    - **Later, not decided:** a backtest rule that trades only when the model is confident enough
      (for example `P(UP) >` a cut-off). The cut-off would be a strategy value, chosen on val by the
      developer in phase 8, and only meaningful if the calibration check shows usable probabilities.
      A post-hoc recalibration (for example temperature scaling fitted on val) is likewise a later
      decision.

## B. Requirements of 2026-12-07 (developer)

These replace proposals 16 and 17 as first written. They are requirements; which of the optional
features end up in the final model is decided by the experiments in B8.

1. **Processing order:**
   1. raw messages;
   2. book reconstruction (ingest);
   3. quality and continuity, which give the block ids;
   4. per-message OFI;
   5. 200 ms resampling and interval aggregation;
   6. feature representation;
   7. causal normalisation;
   8. samples;
   9. DeepLOB.

   OFI is computed **before** resampling, on consecutive rows of the same block.
2. **Separate concepts.**

   | Concept | What it describes |
   |---|---|
   | LOB snapshot | the state of the book |
   | OBI | the current bid/ask imbalance of resting size |
   | OFI | directional change of resting liquidity |
   | absolute OFI | the size of those changes regardless of direction |
   | update count | observed publication activity |
   | book age | time since the last message |

   Order book OFI is **not** traded flow: it mixes placements, cancellations and executions and
   cannot tell them apart.
3. **OFI is the full Cont–Kukanov–Stoikov (2014) definition.** It includes moves of the best price,
   not only changes of size at a fixed price. The formulas are in `data-contract.md`.
4. **Interval aggregates per grid interval `(g − 200 ms, g]`:**
   - `net_ofi`;
   - `absolute_ofi_sum`, the sum of the absolute per-message OFI values;
   - `update_count`;
   - `book_age_ms`.

   They are never computed across a block boundary. No-information is never written as zero activity;
   the rule for this is A7.
5. **Three price representations, one per trained model; never combined in one tensor:**
   - `raw`: the price;
   - `ticks`: `(price − mid) / tick`;
   - `bps`: `(price / mid − 1) × 10⁴`.

   Absolute USD distance is not a separate experiment. With a constant tick (measured: 0.1 $
   throughout) it is `ticks × 0.1`, and the z-score makes the two identical. The only exception would
   be a σ floor, and the level block has none (decision 15). Ticks and bps do differ, because the mid
   moves by a factor of 3 over the period.
6. **Two volume representations:**
   - `raw`;
   - `log1p`, that is `log(1 + size)`.

   Each is followed by the same causal z-score.
7. **DeepLOB is preserved.**
   - The level input stays `W × 40` (`W` = 100 in the paper; A20) in the decision-8 layout. Only the
     meaning of the price and size columns changes.
   - Auxiliary features (`mid_return`, `obi_l1`, `obi_l10`, `net_ofi`, `absolute_ofi_sum`,
     `net_ofi_deep`; A16, A19) are a separate `W × K` input. It bypasses the level convolutions and is
     concatenated per time step with the Inception output, before the LSTM.
   - With `K = 0` the network is the original. Otherwise only the LSTM input width changes, by `K`
     inputs, that is `4 × hidden × K` weights.
   - One implementation, configured; no per-experiment copies.
8. **Controlled ablation.** The experiments are E0–E8 (the former E8 and E9 dropped, A16; E8 reused
   for `net_ofi_deep`, C2) (`evaluation-protocol.md`). Each is compared with its immediate
   reference, and a feature is kept only if val justifies it.

   Held identical between experiments:
   - architecture;
   - splits, horizon, threshold, window and strides;
   - normalisation;
   - optimizer, learning rate and batch size;
   - early stopping and training budget;
   - seeds and metrics.

   Selection uses train and val only, and test stays closed until the configuration is frozen.
9. **The publication regime is treated as a threat to validity.**
   - A descriptive full-period diagnostic documents the switch: its date, message rates and data
     quality. It is documentation only and informs no modelling choice.
   - Every modelling comparison between the regimes, and every scaling statistic, comes from train
     days. Feature selection, rescaling, normalisation and σ floors are among them. The choices are
     judged on val, and the test period informs none of them (`.claude/rules/data-separation.md`).
   - `book_age_ms` is a diagnostic first; on 2026-12-08 both it and `update_count` became
     diagnostics only (A16).
10. **Everything is configurable.** Each representation and auxiliary feature is selected in the
    model's data config (phase 5). It is not in the `features` section, whose values key the shared
    cache (A9). The column order is a fixed schema written to `meta.json`. Every experiment
    records its full feature config.
11. **Split design.** The split dates are chosen so that train contains both regimes, and val and test
    lie in the 100 ms regime, preferably. The dates themselves are the developer's values (set in A12).
    Decision 21 was decided after the split dates (A17).

## C. Proposals and notes (C2–C3 approved 2026-12-12; C4 the developer's note; C1 needs approval)

1. **Training-period experiment (R1, proposed by the developer).**
   - Train on both regimes (452 days), or on the 100 ms regime only (2026-03-20 – 07-31, 134 days;
     the normalisation is unchanged, A17), with identical val days and everything else equal.
   - It shows whether the older data adds predictive value or a harmful distribution shift.
   - Caveat: the 100 ms-only arm also has fewer training days, so the regime effect and the data-size
     effect are confounded. An optional third arm separates them: both regimes, subsampled to the same
     number of training days.
2. **Deep OFI in the ablation (A19, proposed 2026-12-11, approved 2026-12-12).**
   - One new experiment, **E8**: selected price, `log1p`, E7's auxiliary columns `+ net_ofi_deep`;
     reference E7. E0–E7 stay as they are.
   - The number E8 is reused. The former E8 (`update_count`) and E9 (`book_age_ms`) stay dropped
     (A16).
   - Cost: 5 more training runs, about 65 in all.
   - Alternative: place it right after E6 (`net_ofi`), its closest relative. That changes the
     references of E7 and is not recommended.
3. **Feature-report evidence for `net_ofi_deep` (A19, proposed 2026-12-11, approved 2026-12-12).** From train days only,
   next to the existing per-column rolling σ:
   - its correlation with `net_ofi`;
   - the share of its absolute sum that falls in grid intervals with a best-price move, which
     measures the re-indexing effect of A19.

   Descriptive only; it changes nothing by itself. If re-indexing dominates, a price-anchored
   variant would be a new decision for the developer.
   - **Result (run `20261212T120755Z-0554c0`, 452 train days):** correlation with `net_ofi` 0.43
     (0.42 in the 200 ms regime, 0.46 in the 100 ms regime); intervals with a best-price move are
     8.1 % of usable intervals and hold 38 % of the absolute `net_ofi_deep` (36 % and 44 % by
     regime), an upper bound on re-indexing. Per message, the messages that move a best price,
     the only ones on which re-indexing can occur, carry 36 % of `|OFI_deep|` in both regimes.
     Re-indexing is a large part of the column but does not dominate it.
4. **Horizon and threshold after the ablation (developer's note, 2026-12-12).**
   - The ablation runs with the gate's horizon and threshold (10 minutes, 20 bps; ADR 0003 A6),
     fixed throughout (B8).
   - Once it has selected a configuration, the horizon and the threshold may be revisited with that
     configuration: for example 5 or 15 minutes at 20 bps, or 25–30 bps, each 5 seeds, compared on
     val. Changing the label changes the task, so such runs are compared with each other on their
     own labels and with the backtest net of fees, not with the ablation's scores.
   - Not planned yet; a plan for it is written after the ablation.

## D. Open values (developer)

| # | Decision | What it is |
|---|---|---|
| 24 | margin, confidence level and block length of the retention rule | A14; asked in the E0 plan |
| — | latency, sizing, streak length, batch size, LSTM dropout | open; horizon, threshold and fee set in ADR 0003 A5–A6 |

## Consequences

- Phase 3 builds the block ids, per-message OFI, the grid cache (A9) and the per-representation
  statistics. OBI and the mid return are computed when samples are read. Implemented on
  2026-12-08 (PRs #4 and #5); full-period run `20261208T172304Z-d5cf15`.
- A19 amends the phase-3 `features` stage on the phase-4 branch, before the phase-4 runs, so the
  cache is rebuilt once (decision 26). Built 2026-12-12 by run `20261212T112445Z-dbe5fb`, then
  rebuilt the same day by run `20261212T120755Z-0554c0` (key `c47f27…`) after the C3 diagnostics
  joined the stage. That is the current cache: 47 columns, schema version 2, about 45 GiB.
- Phase 6 builds DeepLOB per A15 and adds the auxiliary input path.
- Phase 7 runs the ablation.
- The `lob_zscore` and `lob_relative` feature-set names are retired. A configuration is the triple
  `(price, volume, aux)`, and E0 (`raw`, `raw`, none) is the paper's input when `W` = 100. With
  `W` = 1500 it is the paper's network on a longer window (A20).
- `DataSpec.feature_set` is replaced by these three fields.
- The experiment count grows with seeds. Training time per run is measured in phase 6 before E0
  (A20).
- Ten sequential comparisons on one val split bias the winner's val score upwards. All experiments
  are reported, not only the winners; only the frozen final configuration is scored on test.

## Rejected

- **Concatenating raw, tick and bps prices in one tensor.** The prices would be redundant, the 1×2
  price–size pairing would break, the architecture would have to change, and no single
  representation's effect could be isolated.
- **Absolute USD distance as an experiment.** It is equivalent to ticks under z-scoring (B5).
- **Adding relative prices, `log1p`, OBI and OFI at once** (the first version of proposal 16). A
  change in the result could not be attributed to any one of them.
- **Simple size differences as OFI.** When the best price moves, the old and new sizes belong to
  different price levels, and their difference means nothing.
