# ADR 0003: Labels, decision points and the threshold evidence

- **Status:** accepted except the open values in section D; 2026-12-08, section C on 2026-12-12.
  - Section A: decided by the developer on 2026-12-08; items 5 and 6 on 2026-12-12.
  - Section B: rules fixed earlier elsewhere, restated here because phase 4 implements them.
  - Section C: proposals, approved by the developer on 2026-12-12 (C1–C7, the recommended options).
  - Section D: open values, set at the phase-4 gate or later.
  - **2026-12-16 (ADR 0008, 0009):** the project moves to Bybit's linear perpetual. Fee (A5), horizon
    and threshold (A6) hold for the Bybit spot data only. The new fee is 11 bps; the threshold is open.
- **Deciders:** the developer (decisions and values), Claude (evidence, wording and proposals).
- **Related:**
  - `implementation-plan.md` §4 (phases 4 and 5) and §6 (decisions 6, 7, 11, 18, 19);
  - `evaluation-protocol.md` ("Label", "Decision points"), `data-contract.md` ("Labels"),
    `modelling-logic.md` §5 and §7;
  - ADR 0002 (A4 continuity, A7 edge rule, A9 feature cache, A12 splits, A13 windows inside one
    UTC day);
  - known defects D2 and D5;
  - `.claude/rules/data-separation.md`.

## Context

The original code computed its labels from z-scored prices (D2), so its threshold α = 0.002 was only
ever applied to z-scores and says nothing about real returns (D5). Phase 4 replaces both:

- labels from the raw Float64 mid over a time horizon, on the 200 ms grid of ADR 0002;
- evidence, measured on train days only, from which the developer sets the horizon and the
  threshold at the phase-4 gate.

Before the evidence can be built, four questions need an answer:

- which horizons the evidence covers (decision 18);
- which cost levels it shows, while the backtest costs (decision 11) are still open;
- how decision points are sampled in training and evaluation (decision 19, implemented in phase 5,
  but it fixes what "a sample" is for the class balance);
- what form the threshold takes: a fixed number or a causal, volatility-scaled quantity
  (`evaluation-protocol.md` allows both).

### Evidence for these questions (2026-12-08)

A quick, descriptive measurement on **train days only**, to choose the candidates. It is not the
phase-4 evidence and sets no value.

- **Data:** the full-period feature cache of run `20261208T172304Z-d5cf15` (key `8a24d670…`),
  arrays `price` (level-0 ticks) and `block`.
- **Days:** 12 train days, every 41st day from 2025-05-06 to 2026-07-31: 2025-05-06, 06-16, 07-27,
  09-06, 10-17, 11-27, 2026-01-07, 02-17, 03-30, 05-10, 06-20, 07-31. Both publication regimes are
  included.
- **Method:** `r = mid2[t+h] / mid2[t] − 1` with `mid2 = ask_0 + bid_0` in ticks (exact), for every
  grid point `t` with `block[t] ≥ 0` and `block[t+h] = block[t]` inside the day; all valid points of
  the 12 days pooled.

| Horizon | Valid share | Exact zeros | Median \|r\| (bps) | q33 \|r\| | q90 \|r\| | \|r\| > 2 bps | > 5 bps | > 10 bps | > 20 bps |
|---|---|---|---|---|---|---|---|---|---|
| 1 s | 1.000 | 78.3 % | 0.00 | 0.00 | 0.75 | 1.7 % | 0.1 % | 0.0 % | 0.0 % |
| 5 s | 1.000 | 46.8 % | 0.16 | 0.00 | 2.05 | 10.6 % | 1.3 % | 0.1 % | 0.0 % |
| 10 s | 1.000 | 30.8 % | 0.60 | 0.10 | 3.06 | 19.2 % | 3.5 % | 0.4 % | 0.0 % |
| 30 s | 1.000 | 11.1 % | 1.41 | 0.74 | 5.40 | 38.5 % | 11.6 % | 2.4 % | 0.2 % |
| 1 min | 0.999 | 4.2 % | 2.11 | 1.22 | 7.69 | 51.9 % | 20.7 % | 5.8 % | 0.8 % |
| 2 min | 0.998 | 1.2 % | 3.08 | 1.83 | 10.96 | 64.0 % | 32.6 % | 11.9 % | 2.3 % |
| 5 min | 0.996 | 0.2 % | 4.82 | 2.91 | 17.04 | 76.0 % | 48.6 % | 24.1 % | 7.2 % |
| 10 min | 0.992 | 0.1 % | 6.84 | 4.16 | 23.96 | 83.2 % | 60.9 % | 36.1 % | 13.9 % |
| 15 min | 0.989 | 0.0 % | 8.46 | 5.05 | 30.09 | 86.1 % | 66.9 % | 44.0 % | 19.8 % |
| 30 min | 0.977 | 0.0 % | 12.34 | 7.48 | 43.95 | 90.5 % | 76.8 % | 57.5 % | 32.5 % |
| 1 h | 0.955 | 0.0 % | 17.00 | 10.15 | 64.67 | 93.3 % | 82.9 % | 67.1 % | 44.4 % |

- **Day-to-day variation:** the per-day median \|r\| varies about fivefold:
  - 10 s: 0.0–1.48 bps;
  - 1 min: 0.78–4.12 bps;
  - 15 min: 3.79–17.46 bps.
- **Spread:** the per-day median spread is 0.009–0.016 bps (almost always one tick), so trading costs
  are dominated by fees, not by the spread.
- **Valid share:** it falls with the horizon because a horizon may not cross a gap, a `segment`
  change or midnight (decision 6).

## A. Decided by the developer (2026-12-08; items 5 and 6 on 2026-12-12)

1. **Horizon candidates for the phase-4 evidence (decision 18): 5 s, 10 s, 30 s, 1 min, 2 min, 5 min,
   10 min, 15 min.**
   - Every candidate is a multiple of the 200 ms grid: 25, 50, 150, 300, 600, 1,500, 3,000 and
     4,500 grid steps.
   - Why this range:
     - below 5 s most forward returns are exactly zero (78 % at 1 s), so a three-class label would be
       mostly the absence of a quote change;
     - short horizons are the easiest to classify but move less than any realistic fee: at 10 s only
       0.4 % of \|r\| exceed 10 bps;
     - from 5 min on, a sizeable share of \|r\| clears the cost levels (at 15 min 44 % exceed 10 bps
       and 20 % exceed 20 bps), so classification quality and tradability can be compared on one
       page;
     - the sample loss stays small: at most 1.1 % of grid points at 15 min (valid share 0.989).
   - Rejected:
     - **up to 1 h** (adding 30 min and 1 h): the most tradable horizons, but they cost 2.3–4.5 % of
       samples to the day boundary, each day holds only about 24–48 non-overlapping horizons, and a
       20 s window says little about an hour ahead (decision 20 then deferred longer context; see
       ADR 0002 A20);
     - **short only (1–60 s)**, as in the original code: a classification-only framing in which
       almost no move clears a fee.
   - The developer picks **one primary horizon** from the evidence at the gate (decision 24 uses one
     primary horizon). The list only fixes what the evidence shows.

2. **Cost levels shown in the evidence: 2, 5, 10 and 20 bps, each a round-trip cost in bps of the
   mid.**
   - For each horizon, the evidence shows the share of \|r\| above each level, in total, per regime
     and per day.
   - They are reference lines only. When this was written, decision 11 was open. The fee is now set
     (A5); latency, sizing and streak length stay open. The backtest takes its costs from its own
     config in phase 8.
   - Why these levels: they range from discounted or maker-fee tiers up to two fees of the assumed
     order of 10 bps per side (one taker round trip). Extra levels cost nothing to show.
   - The figure of about 10 bps per side was the project documents' assumption; the developer
     confirmed it for Bybit spot on 2026-12-12 (A5). The spread adds only about 0.01 bps.
   - Rejected: only 10 and 20 bps (too coarse below the fee level); 1–40 bps (no level below 2 bps
     or above 20 bps changes the reading).

3. **Decision-point sampling (decision 19): accepted.**
   - **Training:** stride 5 (1 s, decision 7) over the valid decision points, with a new random
     offset `0 … stride−1` in every epoch. The offset is drawn from the run seed and the epoch
     number, so it is reproducible. Over `stride` consecutive epochs every valid point serves as a
     decision point once.
   - **Validation, test and the backtest:** every valid grid point (stride 1), as a live system
     deciding every 200 ms would. Metrics and P&L are computed on that full set.
   - Why: neighbouring decision points share all but one of the `W` window rows and almost all of
     the horizon, so a stride loses little per epoch and saves five times the training time; the
     moving offset avoids systematically skipping 4 of every 5 points; evaluation on every point
     leaves no sampling choice that could flatter a result.
   - Rejected: a fixed stride with offset 0 everywhere, as in the original code (evaluation would
     see a fixed fifth of the points).
   - Implemented in phase 5 (`WindowDataset`); the acceptance test is the union of `stride`
     consecutive epochs' indices equalling the full valid index.
   - **Clarified 2026-12-12 (ADR 0005 A2):** independent random offsets per epoch would not
     guarantee that union. The offsets of each cycle of `stride` epochs are therefore a seeded
     permutation of `0 … stride−1` (from the run seed and the cycle number), applied to the grid
     position since midnight; every cycle uses every valid point exactly once.
   - Consequence for phase 4: the evidence and the class balance count **every** valid grid point,
     which is the set evaluation will use.

4. **Threshold form: a fixed threshold in bps; the evidence shows its per-day spread.**
   - A candidate threshold `θ` is one number for every day: UP if `r > θ`, DOWN if `r < −θ`,
     otherwise FLAT.
   - Because the per-day median \|r\| varies about fivefold, a fixed `θ` gives a day-dependent class
     balance. The evidence therefore shows, per horizon and candidate threshold, the distribution of
     the daily DOWN / FLAT / UP shares across train days (quantiles, minimum and maximum), next to
     the pooled shares.
   - If that spread is too large for a usable label, a volatility-scaled threshold (for example
     `c ×` a trailing \|r\| scale from days D−5 … D−1, computed causally) becomes a **separate,
     later decision**, with its own evidence from train days. It is not built in phase 4.
   - Why: the simplest form that answers the question; the per-day spread shows whether a more
     complex form is needed before any code is written for it (KISS).
   - Rejected for now: building fixed and volatility-scaled evidence at once (more code and a second
     candidate set before it is known to be needed).

5. **Trading fee (decision 11, partly; 2026-12-12): Bybit spot, 0.1 % per side, 20 bps a round
   trip.**
   - The developer checked Bybit's fees and keeps the spot market, the market of the data.
   - The backtest buys at the ask and sells at the bid (D6), which is taker execution on both sides,
     so the fee is the taker fee on both legs. Maker execution cannot be simulated credibly without
     traded volume (which this archive lacks), so it is not modelled.
   - The spread is not added on top: filling at the ask and the bid of the stored book already pays
     it (about 0.01 bps median).
   - So, of the evidence's cost levels, **20 bps** is the round-trip cost; the other levels stay as
     reference lines.
   - Rejected: the derivatives (perpetual) fees of 2 bps maker and 5.5 bps taker per side (4–11 bps
     a round trip), which the developer first looked at: another market, with a basis to the spot
     price and funding payments.
     **Reopened 2026-12-16 (developer, ADR 0008, 0009):** the data now comes from the perpetual
     itself.
   - Still open in decision 11: latency, position sizing and streak length.

6. **Horizon and threshold (phase-4 gate, 2026-12-12): 10 minutes and 20 bps.**
   - `labels.horizon_s` = 600 (3,000 grid steps), `labels.threshold_bps` = 20.
   - **History.** The developer first set 10 bps, then raised it the same day: below the 20 bps
     round-trip fee (A5), an UP label would include moves that lose money after fees (a +12 bps move
     is UP but nets −8 bps), so the model would be trained partly on untradable moves. With the
     threshold at the fee, UP means "buying now and selling at the horizon clears the fee" (before
     latency, and with the exit fixed at the horizon).
   - **Evidence, `label_report` of run `20261212T120755Z-0554c0` (452 train days):**
     - pooled classes 8.5 % DOWN, 83.1 % FLAT, 8.4 % UP; in the 100 ms regime (the regime of val
       and test) 8.0 / 84.2 / 7.7 %;
     - the daily FLAT share spans 61–99 % (q05–q95), so the class balance depends on the day;
       A4's later, volatility-scaled option stays open;
     - 99.1 % of usable grid points have a label at this horizon.
   - **Supplementary measurements** (2026-12-12, train days, with `hft.labels.forward.labels` on the
     feature cache of that run; ad-hoc scripts, not a pipeline stage):
     - distinct UP/DOWN episodes (runs of equal labels): 185,000 in all, a median of 327 a day,
       at most 30 on the quietest 5 % of days, none on 2 days;
     - 10 minutes at 25 bps: 5.7 / 88.6 / 5.6 %; at 30 bps: 3.9 / 92.1 / 3.9 %, 162 episodes a day,
       none on 8 days;
     - 5 minutes at 20 / 25 / 30 bps: UP and DOWN 4.5 / 2.8 / 1.8 % each; 266 / 165 / 106 episodes a
       day; no episode on 3 / 8 / 18 days;
     - 15 minutes at 20 bps: 11.6 / 76.9 / 11.4 %; 182,000 episodes, 340 a day (the higher share
       comes mostly from longer episodes of the same moves, not from more moves).
   - **Why (developer):** the threshold at the fee makes UP and DOWN tradable after fees; 25 and
     30 bps leave too few events per day to train and to evaluate per day; 10 minutes sits between
     the stronger book signal expected at 5 minutes and the slightly more frequent events at 15.
   - **Consequences:**
     - FLAT is the large majority (83 %), so accuracy is meaningless and the `majority` baseline
       scores 83 %; the selection metric, directional F1, ignores FLAT's share; class weighting in
       training is a phase-6/7 choice for the developer;
     - neighbouring decision points share most of their future, so the effective number of
       independent UP/DOWN moves is far below the 33 million UP or DOWN points of train
       (194 million labelled points in all; episodes above);
     - the horizon and the threshold are fixed for the whole ablation (ADR 0002 B8);
     - with a 5-minute window (ADR 0002 A20) a sample spans 15 minutes of one block and one day.
   - **Revisit after the ablation (developer, 2026-12-12).** The horizon and the threshold stay as
     set until the ablation has selected a configuration. Afterwards they may be revisited with that
     configuration: for example 5 or 15 minutes at 20 bps, or a higher threshold, each a set of
     5 seeds compared on val (ADR 0002 C4).
   - **Brought forward 2026-12-15 (developer, ADR 0007 A1):** a pilot examines the horizon before the
     ablation, because no network told the direction at 10 minutes (ADR 0006 E). The values here
     stay until the developer decides on its result. **Result (ADR 0007 E):** the direction fades with
     the horizon and no horizon comes near the fee. The developer keeps a trading horizon of at
     least 5, ideally 10 minutes (2026-12-16, ADR 0008 A4).

## B. Rules fixed earlier, implemented in phase 4

1. **Label definition** (`evaluation-protocol.md`, D2):

   ```
   r(t) = mid(t + H) / mid(t) − 1
   UP if r > +θ, DOWN if r < −θ, FLAT otherwise
   ```

   - `mid` is the raw `(ask_0_price + bid_0_price) / 2` in Float64, computed from the level-0 ticks
     of the feature cache: the as-of row of each grid point (ADR 0002 A1, A9). It is never computed
     from a representation or a normalised value.
   - The inequalities are strict: `|r| = θ` is FLAT.
   - `H` is a duration, converted to `H / grid_ms` grid steps.
2. **Validity** (ADR 0002 A4, A7, A13; decision 6):
   - a label at `t` exists only if `t` is a usable grid point (`block[t] ≥ 0`) and `t + H` lies in
     the same block as `t` and in the same UTC day;
   - otherwise it is −1. Nothing is filled across a gap, a `segment` change or an invalid row.
3. **Data separation** (`.claude/rules/data-separation.md`):
   - every number that informs the horizon and the threshold comes from **train days only**;
   - the evidence code records the days it read and fails if it reads a day after the end of train,
     as the feature report does;
   - the evidence is shown in total and per publication regime (before / after 2026-03-19, the
     switch day in the total only). Val and test lie in the 100 ms regime, so the train days of that
     regime are the closest to the conditions a result is claimed for.
4. **Legacy α (refactor rule 5):** the old α = 0.002 is recorded in the config as a comment, which
   says that it was only ever applied to z-scores. As a raw return it is 20 bps, which is among the
   candidate thresholds (C3) and equals the chosen threshold, but the threshold comes from the fee
   (A6), not from α.

## C. Proposed on 2026-12-08, approved by the developer on 2026-12-12

1. **When the `labels` stage joins the pipeline: at the gate (recommended).**
   - Phase 4 builds and tests the `labels` stage, but `src/hft/pipeline.py` lists only
     `features → feature_report → label_report` until the developer sets `labels.horizon_s` and
     `labels.threshold_bps`. The gate commit adds the stage and the config block.
   - Why: the runner validates every listed stage's config section before any stage runs, so a
     listed `labels` stage needs values. A placeholder would build a label cache from values nobody
     chose. The real config holds the `labels` block commented out, with the legacy α (B4).
   - Alternative: list it now with the legacy 20 bps and an invented horizon (the original
     `horizon = 100` counted rows, not time, so it has no unchanged equivalent).
   - Done at the gate (2026-12-12, A6): the pipeline is
     `features → feature_report → label_report → labels`, and the config holds the active `labels`
     block with the legacy α as a comment.
2. **Labels for every day, val and test included (recommended).**
   - The label is a deterministic function of the raw mid with values set from train. It is not
     fitted on any split, like the feature cache (`data-separation.md`).
   - Reading val or test labels for a modelling decision stays forbidden; the test guard of the
     phase-5 dataset enforces it for the test split.
   - Alternative: labels only up to the end of val, test labels built by `hft eval --final`. Safer
     against accidental reading, but a second code path for the same function.
3. **Candidate thresholds for the evidence: 0, 0.25, 0.5, 1, 2, 3, 5, 10 and 20 bps.**
   - 0 shows the split when only an exact zero is FLAT (the exact-zero share is large at short
     horizons).
   - 0.25–10 bps covers the measured medians of 0.16–8.5 bps across the horizon candidates.
   - 20 bps is the legacy α applied to raw returns.
   - The evidence also reports, per horizon, the \|r\| quantile at 1/3: the threshold at which FLAT
     holds about a third of the points (balanced classes if the returns are symmetric).
4. **Stages and storage.**
   - `label_report`: the evidence, from the feature cache, train days only. Output `report.json` and
     `report.md` in its cache directory. Its key covers the `features`, `splits`, `label_evidence`
     and `feature_report` sections (the last for `regime_switch`), the features key and its code.
   - `labels`: `cache/labels/<key>/date=D/y.npy` (int8) and `meta.json` (horizon in seconds and
     steps, threshold, `grid_ms`, encoding; per day the points, the first `ts` and the class counts,
     except on test days), separate from the feature cache (`data-contract.md`). Its key covers the
     `features`, `splits` and `labels` sections and the features key, not `label_evidence`.
   - Class encoding: DOWN 0, FLAT 1, UP 2, no label −1.
5. **Config fields carry their unit:** `label_evidence.horizons_s`, `thresholds_bps`,
   `cost_levels_bps`; `labels.horizon_s`, `labels.threshold_bps`. Validation: every horizon is a
   positive multiple of `grid_ms` and shorter than one day; lists are non-empty, without duplicates,
   and without negative values; cost levels are positive.
6. **Quantiles from a fixed histogram.** Holding every \|r\| of 452 train days for 8 horizons would
   take about 12 GB. The evidence therefore counts exactly what can be counted (valid points, exact
   zeros, class shares per threshold, shares above each cost level) and takes the \|r\| quantiles
   from a log-spaced histogram of the non-zero values with about 1 % relative bin width. The
   resolution is stated in the report. Per-day medians are exact (one day fits in memory).
7. **The label function takes integer inputs only:** the mid in half-ticks (`int64`) and the block
   ids (`int32`). A float array raises `TypeError`, so a normalised array cannot reach it (D2:
   "enforce it by type or by function signature").

## D. Open values (developer)

| # | Value | When |
|---|---|---|
| — | volatility-scaled threshold | only if the per-day spread of the class balance calls for it (A4) |
| 11 | latency, sizing, streak length (fee decided, A5) | phase 8 |
| 24 | margin, confidence level and block length of the retention rule | asked in the E0 plan (phase 7) |

## Consequences

- Phase 4 builds `hft.labels` (label function, evidence, stages), the `label_evidence` and `labels`
  config sections, and the tests of D2 and D5. The validity-reviewer reviews it before the gate.
  **Built 2026-12-12**; the evidence is the `label_report` of run `20261212T120755Z-0554c0`
  (452 train days, `report.md` and `report.json`, originally under `cache/label_report/918716e8…`;
  the current copy, reproduced byte for byte by run `20261212T142835Z-c15ffe` at `a5da7aa`, is
  under `f9555079…`). The label
  cache for 10 minutes and 20 bps was built by that run: `cache/labels/3333e987…`, 583 days, 242 MB;
  train 8.5 % DOWN / 83.1 % FLAT / 8.4 % UP; no class counts for the 64 test days.
- No result-producing training starts before the gate sets the horizon and the threshold.
- Phase 5 implements decision 19 in `WindowDataset` and reads the label cache; a valid sample needs
  `y[j] ≠ −1`, which already implies that the horizon stays in the window's block.
- Changing the horizon or the threshold later rebuilds only the label cache, not the features.
- A horizon change after the ablation has started would invalidate every comparison made so far
  (ADR 0002 B8 holds the horizon fixed); the gate is the moment to choose it.
