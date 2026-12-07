# Evaluation protocol

A number is a result only if it was produced under this protocol. The metrics in `results/` and in the
old README were not, and must not be used as targets or sanity checks.

This skill defines **rules**. Every value (date ranges, horizon, threshold, fees, latency) lives in
`configs/` and belongs to the user — see `rules/config.md`.

## Splits

- Chronological date ranges for warm-up, train, val and test, read from the split config. Code holds
  no dates.
- An embargo separates neighbouring splits. Its length is a config value; validation rejects a config
  whose embargo is shorter than `window + horizon + stride` in time.
- Warm-up days feed normalisation statistics only; they never produce training samples.
- No shuffling across split boundaries. Shuffling within train is fine.
- val is for early stopping, model selection and threshold tuning. test is for `hft eval --final` only.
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
- The threshold may be a fixed number or a causal quantity (for example a multiple of trailing spread
  or volatility). Which, and its value, is config.
- Anything that helps choose the threshold is computed on the **train split only**.
- When asked to propose label values, deliver evidence (distribution of `|r|` at the horizon, share
  of exact zeros, class balance per candidate, spread in the same units) and let the user set the
  config.
- The evidence covers every candidate horizon in config. Recommended range (decision 18): 5 s to
  15 min. It also shows the share of `|r|` above each configured cost level (for example one and two
  fees per side), because a horizon can be easy to classify and still move less than the fee. Median
  `|r|` on sample days: 0.5–2.1 bps at 10 s, 1.9–5.6 bps at 60 s; fees are of the order of 10 bps per
  side (decision 11).

## Decision points

- A decision point is a grid point `t` with a valid sample (window and horizon in one block).
- Training may subsample decision points with a stride; with decision 19 the offset changes per
  epoch (seeded), so every point is used over the epochs.
- val, test and the backtest use **every** valid decision point (decision 19), as a live system
  deciding every grid step would. Metrics and P&L are computed on that full set.

## Metrics

Always reported together, per split:

- class distribution (true and predicted)
- confusion matrix
- per-class precision / recall / F1
- macro F1, directional F1 (mean of UP and DOWN F1), MCC
- log-loss when the model outputs probabilities
- the same metrics **per day**, then mean ± std across days

Tick-level samples overlap and are autocorrelated. Do not quote significance from the number of ticks;
use the across-day spread.

## Baselines

Every report shows these next to the model, evaluated on the same samples. Each is a separate
`Forecaster`, not part of DeepLOB: deliberately trivial predictors that show what can be achieved
without learning anything. If 70 % of the samples are FLAT, `majority` scores 70 % accuracy without
looking at the data, so a model at 71 % has learned almost nothing.

When DeepLOB is trained on more than one feature set (decision 16), each version is a row of the same
table.

| Baseline | Rule |
|---|---|
| `majority` | always the most frequent train class |
| `stratified` | random draw from the train class distribution (seeded) |
| `persistence` | sign of the realised return over the previous horizon, same threshold as the label |
| `imbalance_l1` | level-1 size imbalance `(bid_0_size - ask_0_size) / (bid_0_size + ask_0_size)`, cut-offs tuned on val |

A model that does not beat `persistence` and `imbalance_l1` on val has no result worth reporting.

## Backtest rules (`hft.backtest`)

- Fees per side, latency and position sizing are config values. Config validation rejects zero fees
  and zero latency unless a field explicitly marks the run as a frictionless diagnostic.
- Buys fill at the ask, sells at the bid. Never at mid.
- A signal produced at tick `j` can only trade at a later tick.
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
- [ ] Per-day mean ± std shown
- [ ] Backtest net of fees, spread and latency
- [ ] Test split untouched unless this is a logged final run
