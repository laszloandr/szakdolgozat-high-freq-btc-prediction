# ADR 0007: The horizon pilot, the simple signals and clusters on a relative scale

- **Status:** accepted, 2026-12-15 (approved by the developer the same day; the simple signals of A3
  at the developer's request). Implemented on branch `refactor/phase-6-models`; not run yet.
- **Deciders:** the developer (approval, the baselines), Claude (evidence, design, wording).
- **Related:** ADR 0006 (E: the window pilot's result), ADR 0003 (A1, A5, A6), ADR 0002 (A14, A19, C4);
  `implementation-plan.md` §6 (decisions 18, 20, 33–36); `evaluation-protocol.md`.

## Context

1. At 10 minutes and 20 bps no variant of the window pilot told the direction (AUC 0.51–0.53) or gave
   a signal (ADR 0006 E). An ablation of inputs there would compare noise for 38–40 hours.
2. On train days raw `obi_l1` orders the direction with an AUC of 0.73 at 5 s, 0.59 at 30 s and 0.515
   at 10 minutes, and its strongest 1 % of points are worth just under 1 bp at every horizon
   (ADR 0006 E). There is a short-lived signal; whether a network adds to it is unknown.
3. The approved clusters (ADR 0006 A8) stayed empty: `|P(UP) − P(DOWN)| ≥ 0.2` was never reached for
   long (the largest was 0.02–0.24, by seed and variant). Their reported agreement of 0.81–0.96
   measured a permanent lean: variant A with seed 0 leaned to DOWN at 99 % of the points.

## A. Decided (2026-12-15)

1. **The horizon is examined before the ablation.** ADR 0003 A6 and ADR 0002 C4 deferred this until
   after it. `labels` in the config stays at 600 s and 20 bps until the developer decides otherwise.
2. **Design.** The window pilot's variant A (100 rows of 200 ms, 1,500 rows of history) with its
   training settings and seeds, once per horizon; only the labels differ:

   | Horizon | 10 s | 30 s | 1 min | 2 min | 5 min | 10 min |
   |---|---|---|---|---|---|---|
   | Threshold, bps | 0.25 | 0.86 | 1.35 | 1.99 | 3.24 | 4.74 |

   Each threshold is the 1/3 quantile of `|r|` on train days (`label_report`), so the three classes
   are about equally frequent. A 20 bps threshold would leave 0.1 % of the points at 10 s. The
   10-minute row shows whether the direction was missing because UP and DOWN were rare.
3. **Simple signals instead of `obi_l1` alone** (developer):
   - `obi_l1`, `obi_l10`: the imbalance at the decision point;
   - `net_ofi`, `net_ofi_deep`: the order flow of the last second. A single 200 ms step is mostly
     zero, and on train days 1 s ordered the direction better than 20 s;
   - a multinomial **logistic regression** on all six auxiliary features, each as its last row, its
     mean over 1 s and over 20 s: 18 inputs, the lookback of variant A.
4. **The question, fixed before the run, per horizon:** does DeepLOB order the direction within a day
   better than **every one** of the five? The metric is the direction AUC of the moves within a day,
   averaged over the days; the verdict is ADR 0006 A6's with D's W1. Requiring all five makes a yes
   harder with every baseline added. **Every horizon is judged on its own.** The report also says
   whether a neighbouring horizon agrees, which makes a chance yes less likely, but it is no
   condition. A no is *not shown*, never *no better*.
   - Revised by the developer on 2026-12-15, before any result: the same day a yes had first needed a
     neighbouring yes. That would lower the already low power further and could throw away a
     valuable result.
5. **Second question:** what the strongest 1 % of the points earn before costs, against the 20 bps fee.
6. **Clusters are judged on a relative scale** (decision 36), for every scorer and horizon. The
   absolute rule and the success gate of ADR 0006 stay as they are, for a model that gets that sure.

## B. Design

1. **Relative scale.** A score `x` (`log P(UP) / P(DOWN)`, or a simple signal) becomes
   `z = (x − median) / MAD` over the previous 5 val days, so the first 5 have none. A MAD of 0 is
   replaced by the mean absolute deviation. `|z| ≥ 1` is a vote; a point weighs at most 5.
2. **Clusters** open and close by the shares of ADR 0006 A8 over trailing 1, 5, 10 and 15 minutes.
3. **Consistency:** agreement `K = |Σz| / Σ|z|`, duration, time open. It reads predictions only.
4. **Correctness:** hit rate (the right side among the moves) and gross bps over the horizon after
   the opening, once per cluster, against the same clusters paired with another day's returns.
5. **What persistence adds:** openings minus votes outside a cluster (none open; the votes that build
   one up included); and, *matched*, votes inside a cluster minus those outside of the same day and
   strength.
6. **Composite:** the mean gross bps of the clusters weighted by `K`, minus that null. A consistent error
   costs as much as a consistent hit earns, so persistence alone scores nothing.
7. **The strongest 1 %** are the points above the 99 % quantile of `|z|` over the previous 5 days that
   have a `z`: usable live, so the realised share may differ. It starts on the 11th val day. A skewed
   score takes them nearly all on one side, so the report adds the share of UP, the range of the daily
   share and the gross bps beyond the drift of the side taken.
8. **Uneven events** are averaged over all events of a seed, and whole days are resampled
   (`compare.pooled`), in the blocks of ADR 0006.
9. **The logistic regression** is fitted by Newton's method on the samples the network sees with the
   first seed, all four epochs together (about 2.6 million): no seed, no learning rate.
10. **Labels** of each horizon come from the pipeline's `labels` stage (about 35 s and 240 MB each).
11. `hft pilot-report <run_id>` redoes this analysis too.

## C. What it cannot show

- **The network does not see the six features.** It reads prices and sizes (E0); the regression
  reads features computed from them, and from every message between two grid rows for the flows. A
  regression that wins may owe it to its inputs; the ablation's E7 and E8 give both the same.
- **Short training**, as in the window pilot: a network that loses may be undertrained.
- **Thresholds differ by horizon**, so log-losses and class metrics do not compare between horizons.
- **Gross bps are mid to mid**, without spread, latency or overlap between positions.
- **Six horizons, six scorers, four scales:** outside the fixed question some verdicts arise by chance.
- **Val is used again,** and for the choice of a horizon; the test split stays closed.

## Evidence

**Relative clusters on the window pilot's predictions** (ad-hoc, run `20261215T155114Z-d45fdc`, 10
minutes ahead, 5-minute scale, 55 val days; rules set before the outcomes were read):

| | A day | Median | Open | Agreement | Hit %, cluster / isolated | Difference (95 %, days) | Gross bps |
|---|---|---|---|---|---|---|---|
| A | 31 | 7.3 min | 38 % | 0.81 | 52.0 / 50.4 | +1.6 (0.3 … 2.8) | 0.46 / 0.17 |
| B | 28 | 7.3 min | 33 % | 0.76 | 51.2 / 50.2 | +0.9 (−0.2 … 2.3) | 0.39 / 0.10 |
| C | 37 | 7.0 min | 42 % | 0.85 | 49.5 / 50.4 | −0.9 (−2.0 … 0.2) | 0.06 / 0.18 |
| D | 41 | 7.8 min | 48 % | 0.93 | 49.9 / 50.0 | −0.2 (−1.4 … 1.0) | −0.04 / 0.05 |
| `obi_l1` | 27 | 4.7 min | 11 % | 0.71 | 51.8 / 52.0 | −0.2 (−3.0 … 2.7) | 0.77 / 0.54 |

Persistent clusters exist, but for the networks they are not shown to beat isolated votes: A's
difference does not survive the seeds' spread and is gone at 10 and 15 minutes.

**The null is calibrated:** on 200 synthetic series with clusters unrelated to the returns, 3 % (hit
rate) and 7.5 % (gross) of the p-values fell below 0.05, and the mean hit rate was 50.3 %.

**Rehearsal** (run `20261215T200856Z-afedb6`, real data, uncommitted tree): 1.42 hours projected for
18 trainings and 6 sets of simple signals (85 s each). The window pilot's rehearsal was 14 % low for
variant A, so about 1 h 45 min with the label caches.

## D. Validity review (2026-12-15)

The validity-reviewer read the uncommitted code and ran experiments on synthetic data. Nothing
critical. Confirmed: prices, sizes and flows after a moment change nothing before it; the scale, the
cut-off, the clusters and the regression's inputs look back only; the splits and the embargo hold at
every horizon; all scorers share points and outcomes; the regression is fitted on exactly the first
seed's samples; every signal is positive for UP; the window pilot behaves as before the refactor.

| Finding | Resolution |
|---|---|
| W1 the strongest 1 % of a skewed score lie on one side, so gross bps hold its drift | Fixed: share of UP, daily share range and gross bps beyond the drift in the report |
| W2 the tables showed only the interval over days, which leaves the seeds' spread out | Fixed: a star where the verdict holds, seeds included; clearing the fee needs every seed and both intervals |
| W3 six horizons: up to 12–28 % for one false yes if they were independent; and little power: with a seed spread of 0.005 a true AUC gain of 0.01 is found 44 % of the time | **Decided (developer):** a neighbouring yes is reported, not required (A4), to keep the power there is; the report says *not shown* and names the power |
| W4 seven of 12 mutants survived the tests | Fixed: a planted case for each; all seven and three new ones are caught |
| S1 half of all points are votes by construction | The share of votes is in the report |
| S2 "isolated" included the votes building up a cluster | Renamed: outside a cluster |
| S3 one finished seed of a network could give a verdict in the pooled metrics | Fixed |
| S4 the drift covered other days than the strongest points; wording of the weighted return | Fixed |

The reviewer did not re-check the fixes.

## Rejected

- **20 bps at every horizon:** almost no UP or DOWN at the short ones.
- **Lowering `vote_min` of the absolute rule:** it would vote on the lean.
- **DeepLOB with the auxiliary features here:** that is the ablation's question.
- **Choosing the best simple signal on val and comparing with it alone:** the choice would use the
  same days as the comparison.
