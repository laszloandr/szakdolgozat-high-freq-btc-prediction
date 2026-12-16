# Evaluation protocol

A number is a result only if it was produced under this protocol. The metrics in `legacy/results/`
and in the old README were not, and must not be used as targets or sanity checks.

This document defines **rules**. Every value (date ranges, horizon, threshold, fees, latency) lives
in `configs/` and belongs to the user — see `.claude/rules/config.md`.

**2026-12-16 (ADR 0009):** new work moves to Bybit's linear perpetual on a 1-second grid. The rules below
(splits, no look-ahead, paired comparison, closed test split) stay; the dates, horizon, threshold, fee,
utility weights, order book baselines and ablation were set for Bybit spot. Dates and fee are decided
again (ADR 0009 A), the rest is open. Past volatility joins the baselines for "does it move".

## Splits

- Chronological date ranges for warm-up, train, val and test, read from the split config. Code holds
  no dates.
- An embargo separates neighbouring splits. Its length is a config value; validation rejects a config
  whose embargo is shorter than `window + horizon + stride` in time (ADR 0005 B5). With windows and
  horizons inside one UTC day (decision 6), one embargo day always suffices.
- Warm-up days feed normalisation statistics only; they never produce training samples.
- Design (ADR 0002 B11): train contains both Bybit publication regimes (200 ms before 2026-03-19,
  100 ms from then on); val and test lie in the 100 ms regime, the conditions the result is claimed
  for. The dates are config values set by the developer. Set on 2026-12-08 (ADR 0002 A12):
  - train 2025-05-06 – 2026-07-31, after 5 warm-up days;
  - embargo 2026-08-01;
  - val 2026-08-02 – 09-30;
  - embargo 2026-10-01;
  - test 2026-10-02 – 12-04.
- The 5-day rolling normalisation is a causal online statistic and runs on every day. Values chosen
  once from data (σ floors, threshold, cut-offs) come from train.
- Full-period diagnostics may document the data. Every data-derived modelling choice (features,
  rescaling, normalisation, σ floors, threshold) comes from train and is judged on val
  (`.claude/rules/data-separation.md`).
- No shuffling across split boundaries. Shuffling within train is fine.
- val is for early stopping, model selection and the tuning of decision cut-offs (the `imbalance_l1`
  cut-offs, any later confidence cut-off). The label threshold comes from train evidence (ADR 0003
  A6). test is for `hft eval --final` only.
- Walk-forward (rolling re-fit) is an optional second mode with the same embargo rule per fold; the
  test split stays outside all folds.

## Label

Three classes from the forward return of the raw mid price over a time horizon:

```
r(t) = mid(t + horizon) / mid(t) - 1
y    = UP if r > +threshold, DOWN if r < -threshold, else FLAT
```

- The horizon is a duration, not a tick count. `mid` is raw Float64. As-of lookup and gap rule are in
  `data-contract.md`.
- The threshold is a fixed number in bps (ADR 0003 A4). Set at the gate on 2026-12-12: horizon
  600 s, threshold 20 bps, the round-trip fee (ADR 0003 A6); revisited only after the ablation
  (ADR 0002 C4). A causal, volatility-scaled threshold remains a possible later decision.
- Anything that helps choose the threshold is computed on the **train split only**. The same holds
  for the σ floors of the normalisation (decision 15).
- The evidence for the horizon and the threshold is the `label_report` stage:
  per candidate horizon, the |r| distribution, exact zeros, the class balance per candidate threshold
  pooled and per day, the shares above the cost levels and the median spread, in total and per
  publication regime (ADR 0003 C3–C6).
- When asked to propose label values, deliver evidence (distribution of `|r|` at the horizon, share
  of exact zeros, class balance per candidate, spread in the same units) and let the user set the
  config.
- The evidence covers every candidate horizon in config. Candidates (decision 18, ADR 0003 A1): 5 s
  to 15 min. It also shows the share of `|r|` above each configured cost level (for example one and
  two fees per side), because a horizon can be easy to classify and still move less than the fee.
  Per-day median `|r|` on 12 train days: 0.0–1.48 bps at 10 s, 0.78–4.12 bps at 1 min (ADR 0003).
  The fee is 10 bps per side, 20 bps a round trip (decision 11, ADR 0003 A5).

## Decision points

- A decision point is a grid point `t` with a valid sample (window and horizon in one block and one
  UTC day, decision 6).
- Training may subsample decision points with a stride; with decision 19 the offset changes per
  epoch: the offsets of each cycle of `stride` epochs are a seeded permutation, so every point is
  used exactly once per cycle (ADR 0005 A2). The order within an epoch is a seeded shuffle inside
  chunks of at most 64 train days (ADR 0005 A8); it changes which points share a batch, never which
  points are used. Batch content does not depend on the number of threads that prepare it (A9).
- val and test metrics use **every** valid decision point (decision 19). A valid point needs its
  label, so the next horizon must stay in one block and one day: the metrics describe the labelled
  population, which every report states.
- The backtest decides at every grid point whose window is valid, **without** the label condition,
  as a live system would: whether a gap or a restart comes within the horizon is not known at `t`
  (D20, phase 8).

## Metrics

Always reported together, per split:

- class distribution (true and predicted)
- confusion matrix
- per-class precision / recall / F1
- macro F1, directional F1 (mean of UP and DOWN F1), MCC
- log-loss when the model outputs probabilities
- calibration of the probabilities: per class a reliability table (count, mean predicted
  probability and observed frequency per probability bin) and the expected calibration error
  (decision 27, ADR 0002 A21); reported, not a selection metric
- the same metrics **per day**, then mean ± std across days
- the same metrics **per publication regime** (before / after 2026-03-19, ADR 0002) wherever a split
  contains both

Tick-level samples overlap and are autocorrelated. Do not quote significance from the number of
samples. The across-day spread shows stability; it is **not** a significance test. Two models are
compared by **paired per-day differences** of the selection metric on the same samples, with a
method that allows for dependence between days (for example a block bootstrap over days). The
method and its parameters are decision 24.

Every DeepLOB configuration is trained with 5 predefined seeds, a fixed list in config (decision 24),
and the seed-to-seed spread is reported next to the difference between configurations. Seeds make
CPU runs repeatable; MPS is not fully deterministic, and the run record names the device.

## Baselines

Every report shows these next to the model, evaluated on the same samples. Each is a separate
`Forecaster`, not part of DeepLOB: deliberately trivial predictors that show what can be achieved
without learning anything. With the chosen labels 83 % of train points are FLAT (ADR 0003 A6), so
`majority` scores 83 % accuracy without looking at the data, and a model at 84 % has learned almost
nothing.

When DeepLOB is trained on more than one input configuration (ablation, below), each one is a row of
the same table.

| Baseline | Rule |
|---|---|
| `majority` | always the most frequent train class |
| `stratified` | random draw from the train class distribution (seeded) |
| `persistence` | sign of the realised return over the previous horizon, same threshold as the label |
| `imbalance_l1` | level-1 size imbalance `(bid_0_size - ask_0_size) / (bid_0_size + ask_0_size)`, cut-offs tuned on val |

A model that does not beat `persistence` and `imbalance_l1` on val has no result worth reporting.

`persistence` needs `mid(t − horizon)` in the same block and UTC day as `t`. Where it does not exist
(0.43 % of the train points at `W` = 1500) the baseline says FLAT: it has no signal (ADR 0006 B4).

## Selective prediction and directional clusters (ADR 0006)

Reported next to the point metrics, which stay as they are. All of it is computed from stored
probabilities; its values are the `evaluation` config section (decision 34).

- **Asymmetric utility.** Relative to a correct UP or DOWN (+1): FLAT before a move −0.1, a signal on
  FLAT −1.3, the opposite direction −3.6. The decision maximises the expected utility of the
  predicted probabilities. *Trade utility* leaves out missed moves, so a model that only says FLAT
  gets exactly 0.
- **Selective prediction.** Precision, opposite rate, hit rate (right among the signals followed by a
  move) and net bps of the most confident 0.5, 1, 2, 5 and 10 % of points. The share needs the whole
  period, so it compares models and is no trading rule.
- **Directional clusters.** Predictions aggregated over trailing windows of 1, 5, 10 and 15 minutes,
  strictly causal. Agreement, duration and time open describe the predictions only; correctness is
  the label at a cluster's opening, once per cluster. A persistent wrong signal scores negative.
- **Shuffled-days null.** The same clusters scored with another day's labels at the same time of day:
  what does not beat it is persistent, not right.
- **Success gate.** Signals that earn (interval above 0), enough of them, better than `persistence`
  and `imbalance_l1`, and clusters that beat the null. All four are needed.
- Neighbouring points share almost all of their horizon, so every interval is bootstrapped over days.
- None of this is the backtest: moves are measured on the mid, without latency (phase 8).

The **window pilot** (decision 33) uses one val point a minute, every 10 s in its last epoch, instead
of every point. Its numbers choose the window and are no result.

**On a relative scale (ADR 0007, decision 36).** A weak model never reaches the absolute vote and
leans to one side all day, so scores are also measured against their own previous 5 days (median,
median absolute deviation). On that scale:

- a network is compared with `obi_l1`, `obi_l10`, `net_ofi`, `net_ofi_deep` and a logistic regression
  on the six auxiliary features, by the direction AUC within a day;
- clusters are compared with isolated votes, also at equal strength on the same day, and with the
  same clusters on another day's returns;
- the agreement-weighted gross return above that null joins consistency and correctness.

The **horizon pilot** (decision 35) used it at six horizons (run `20261215T211821Z-08b7c2`, ADR 0007 E).
Its numbers inform the horizon and are no result. Its ranking of the networks and the regression
ignores P(FLAT) (D21); rank by `P(UP) − P(DOWN)` before using these parts again.

## Ablation of input representations (ADR 0002)

The aim is the input from which the **same** DeepLOB learns best, not a larger model. Each experiment
changes one setting against its reference:

| Exp. | Price | Volume | Auxiliary | Reference |
|---|---|---|---|---|
| E0 | `raw` | `raw` | none | baselines |
| E1 | `ticks` | `raw` | none | E0 |
| E2 | `bps` | `raw` | none | E0, E1 |
| E3 | better of `ticks` / `bps` | `raw` | `mid_return` | that representation without it |
| E4 | selected | `log1p` | `mid_return` | selected reference |
| E5 | selected | `log1p` | + `obi_l1`, `obi_l10` | E4 |
| E6 | selected | `log1p` | + `net_ofi` | E5 |
| E7 | selected | `log1p` | + `absolute_ofi_sum` | E6 |
| E8 | selected | `log1p` | + `net_ofi_deep` | E7 |

`update_count` and `book_age_ms` are diagnostics only and never model inputs (ADR 0002 A16), so
the former E8 and E9 are dropped. The number E8 is reused for the deep order flow column
`net_ofi_deep` (decision 26, ADR 0002 A19 and C2, approved 2026-12-12).

Rules:
- "raw" is before the causal z-score; every variant gets the same normalisation.
- Held equal:
  - architecture (decision 25);
  - splits, horizon, threshold, window, strides, the training chunk size (`train_chunk_days`,
    ADR 0005 A8), `norm_scope` and `k`;
  - optimizer, learning rate, batch size, early stopping and training budget;
  - seeds and metrics.

  An auxiliary block changes the LSTM input width; the parameter count is recorded per run.
- The experiments use one sample set (decision 22), so the per-day comparisons are paired.
- Fixed before E0 (decision 24, 2026-12-08; ADR 0002 A14):
  - selection metric: directional F1 on val;
  - retention: the per-day paired difference against the reference, averaged over seeds per day,
    with a block-bootstrap confidence interval over days whose lower bound exceeds a margin. The
    margin, confidence level and block length are the developer's values;
  - 5 seeds per configuration, a fixed list in config;
  - one primary horizon: 600 s, threshold 20 bps (ADR 0003 A6);
  - E4+ carries the best of E0–E3; optional E3b (`raw` + `mid_return`) if `raw` wins E0–E2.
- Architecture: the paper's DeepLOB with its temporal 4×1 convolutions (decision 25), fixed through
  every experiment.
- A setting that does not improve on its reference on val is not carried forward. The sequence may
  stop early. The final set is checked by removal: each kept feature is dropped once.
- Decisions use train and val only. Every experiment is reported, not only the winners, because ten
  sequential choices on one val split make the winner's val score optimistic. Only the frozen final
  configuration is evaluated on test.
- Directional F1, macro F1, per-class P/R/F1, MCC, log-loss, the calibration table and error
  (decision 27), the per-day distribution, the per-regime breakdown and the backtest's net result
  are reported for every experiment.

## Training-period experiment (R1, proposed)

Does the older 200 ms-regime data help or hurt?
- Train on both regimes, against train on the 100 ms regime only.
- The val days are identical in both arms, and so is everything else.
- The 100 ms-only arm has fewer training days, so an optional third arm trains on both regimes
  subsampled to the same number of days; it separates the regime effect from the data-size effect.
- The comparison is paired per day on val, like the ablation. It runs on the configuration the
  ablation selected.

## Backtest rules (`hft.backtest`)

- Fees per side, latency, position sizing and the streak length are config values (decision 11;
  latency, sizing and streak length still open). Config validation rejects zero fees
  and zero latency unless a field explicitly marks the run as a frictionless diagnostic.
- Fee: Bybit spot taker, 0.1 % per side (20 bps a round trip), decided 2026-12-12 (ADR 0003 A5).
  The spread is not added separately: fills at the ask and the bid pay it.
- Buys fill at the ask, sells at the bid. Never at mid.
- A signal produced at grid point `j` can only trade at the first row with `ts ≥ ts[j] + latency`.
- The market is 24/7: no sessions, no end-of-day close, annualisation on calendar days.
- Report gross and net P&L, number of trades, turnover, average holding time, max drawdown, Sharpe on
  daily net returns, and buy-and-hold over the same period. A strategy that is profitable only gross is
  reported as unprofitable.

## Final test procedure

1. Model and all thresholds are frozen; the config is committed.
2. `uv run hft eval --final --run <run_id>` — the only code path that may read the test split.
3. Append one line to `docs/test-log.md`: date, run id, git sha, headline metrics.
4. No further tuning of that model against the reported numbers. A changed model is a new entry.

## Checklist before reporting a result

- [ ] Splits and embargo from config; config validated
- [ ] Labels from raw mid; threshold evidence from train only
- [ ] Baselines in the same table
- [ ] Class distribution shown
- [ ] Per-day mean ± std shown; per-regime metrics where a split spans both regimes
- [ ] Model comparisons paired per day; seeds and device recorded
- [ ] Full feature configuration (`price`, `volume`, `aux`) in the run record
- [ ] Backtest net of fees, spread and latency
- [ ] Test split untouched unless this is a logged final run
