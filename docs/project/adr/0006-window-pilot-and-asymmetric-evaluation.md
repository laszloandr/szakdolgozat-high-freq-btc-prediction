# ADR 0006: The window pilot and the asymmetric, clustered evaluation

- **Status:** accepted, 2026-12-15 (design approved by the developer the same day). Implemented on
  branch `refactor/phase-6-models`; the pilot ran the same day (result in section E). The three
  stricter rules of section D (W1–W3) and the values of B9 were approved by the developer the same
  day, before any result.
- **Deciders:** the developer (requirements, design, values), Claude (evidence, definitions, wording).
- **Related:**
  - `implementation-plan.md` §4 (phases 6–7) and §6 (decisions 9, 10, 19, 20, 24, 27, 33, 34);
  - ADR 0002 (A14, A15, A20, A21), ADR 0003 (A5, A6), ADR 0005 (A8–A10);
  - `evaluation-protocol.md` ("Selective prediction and directional clusters");
  - known defects D8, D14, D16, D19, D20.

## Context

1. **The ablation does not fit its machine.** It was planned as about 65 runs at `W` = 1500 and
   stride 5 before anyone had timed the model. Ad-hoc probes of 2026-12-15 (synthetic tensors, the
   paper's DeepLOB with 60,947 parameters, Apple M4 Pro, 16 GPU cores, MPS):

   | `W` | `B` | Training, samples/s | With `torch.compile` | Inference, points/s | GPU memory |
   |---|---|---|---|---|---|
   | 7 | 256 | – | 81,300 | 451,600 (`B` 1,024) | 0.1 GB |
   | 100 | 1,024 | 10,600 | 14,800 | 52,000 | 2.5 GB |
   | 100 | 256 | – | 13,700 | – | 1.2 GB |
   | 1500 | 256 | 750 | 1,090 | 3,390 | 7.9 GB |
   | 1500 | 1,024 | out of memory at a 14.2 GiB limit | – | – | – |

   An epoch at stride 5 (38.5 million samples) is 9.7–14.3 hours at `W` = 1500 and about 1 hour at
   `W` = 100. The GPU is the limit: the data path gives 49 thousand samples/s on one thread at
   `W` = 1500 (ADR 0005). Two processes at once give 17,700 samples/s together at `W` = 100
   (20 % more), three or four about 18,000.
2. **Which input is worth its price is unknown.** 20 s at 200 ms, 5 minutes at 200 ms and 5 minutes
   at 3 s differ in lookback, in resolution and by a factor of 13 in cost. Claude had claimed that
   losing the fast changes of the book matters less than a short lookback; the developer objected
   that this is a hypothesis to test.
3. **Point metrics miss what a trader would value.** The developer (2026-12-15): saying FLAT before a
   move is acceptable, a wrong direction is not, the opposite direction least of all; and
   predictions that are mostly UP for 5–15 minutes, with a few FLAT or DOWN among them, may be one
   valuable signal.

**Evidence from train days** (452 days, points every 10 s with 1,500 rows of history, ad-hoc,
2026-12-15):

| Quantity | Value |
|---|---|
| Realised move given UP or DOWN | mean 35.3 bps, median 29.0 |
| Net of the 20 bps fee: right direction, FLAT, opposite | +15.3, −20, −55.3 bps: 1 : −1.3 : −3.6 |
| Precision that breaks even without opposite errors | 20 / 35.3 = 57 % |
| Given UP or DOWN now, the same side 1 / 5 / 10 / 15 minutes later | 73 / 39 / 17 / 16 % |
| … the opposite side | 0.2 / 5 / 18 / 17 % |
| Uninterrupted directional runs of at most 30 s | 55 % |

So the direction does not outlive the 10-minute horizon, and single labels flicker around the
threshold.

## A. Decided by the developer (2026-12-15)

1. **A 2 × 2 pilot before the ablation.** DeepLOB on E0, decided on val:

   | | `W` | Row step | Lookback |
   |---|---|---|---|
   | A | 100 | 200 ms | 19.8 s |
   | B | 7 | 3 s | 18.0 s |
   | C | 1500 | 200 ms | 299.8 s |
   | D | 100 | 3 s | 297.0 s |

   D − A is the disputed question; C − A and D − B the effect of the lookback; B − A and D − C that of
   the resolution; (C − A) − (D − B) their interaction. Decision 20 (`W` = 1500) is open again until
   the result.
2. **The same samples for all four.** A decision point needs 1,500 continuous rows whatever the
   window (`history_rows`); this costs A 0.4 % of the train points. A window takes every
   `row_step`-th row: snapshots, not averages. The 200 ms feature cache and its statistics are
   unchanged.
3. **The same training for all four.** All 452 train days, one sample a minute (stride 300, 642
   thousand an epoch, the offset permuted per epoch as before), 4 epochs without early stopping
   (about 10,000 updates), `B` = 256, AdamW, learning rate 1e-3, weight decay 1e-4, no dropout,
   chunks of 32 days; seeds 0, 1, 2. One seed gives all four the same initial weights and the same
   batches in the same order. `torch.compile` on the level stack.
4. **Validation.** All 60 val days: one point a minute after epochs 1–3, one every 10 s after the
   last (about 506 thousand). Predictions are made at every point with a valid window, labelled or
   not (D20).
5. **Budget: 3–4 hours.** The run goes seed by seed and starts no seed that would not fit into 4
   hours.
6. **Comparison.** Primary: log-loss, as the paired daily difference averaged over the seeds. A
   difference counts if every seed agrees on its sign and the 95 % interval of a block bootstrap
   over days (blocks of 5) excludes zero; otherwise the pair is *inconclusive*, which is not
   equality. Log-loss rather than directional F1, because 83 % of the labels are FLAT and a briefly
   trained network may never say UP or DOWN. The ablation's selection metric (decision 24) is
   unchanged. These values are the pilot's and do not settle decision 24's open ones.
7. **Asymmetric utility**, relative to a correct directional signal:

   | What happened | Right direction | FLAT | Opposite |
   |---|---|---|---|
   | UP or DOWN | +1 | −0.1 | −3.6 |
   | FLAT | −1.3 (either direction) | 0 | – |

   A lenient matrix (+1, −0.1, −0.5, −2) shows how far a conclusion depends on it. Training stays
   plain cross-entropy: the asymmetry enters through the decision, so the probabilities stay
   probabilities and the costs can change without a new model.
8. **Directional clusters**, causal, on trailing windows of 1, 5, 10 and 15 minutes: a vote needs
   `|P(UP) − P(DOWN)| ≥ 0.2`; a cluster opens at 60 % agreement and at most 20 % opposition, and
   closes below 40 % agreement, above 40 % opposition, when the side turns, at a gap and at midnight.
9. **The success gate.** A model is successful only if all four hold:
   1. its signals earn: trade utility above 0, lower bound of the 95 % interval included. A model
      that only says FLAT gets exactly 0;
   2. enough signals: at least 0.5 % of the points, on at least 20 val days;
   3. it beats `persistence` and `imbalance_l1` on trade utility (rule of item 6);
   4. its clusters are more precise than the shuffled-days null.

   The gate judges a model; it does not choose between A, B, C and D.

## B. Design

1. **Row step.** `dataset.row_step` (1: every row) and `dataset.history_rows` (default: the rows the
   window spans). Auxiliary columns are refused with a row step above 1: they hold changes per 200 ms
   and would have to be summed, with statistics of their own. Both values are in `DataSpec`, which is
   saved with a model and compared before it predicts (D16).
2. **Unlabelled points.** `WindowDataset(labelled=False)` serves every point with a valid window, with
   `y` = −1 where the horizon is not whole; refused for training.
3. **DeepLOB** follows ADR 0002 A15: 60,947 parameters, `4 × 64 × K` more with auxiliary columns. The
   4×1 kernels are padded with one row before and two after. One input row reaches 23 rows of the
   level stack's output. `W` = 7 works: every layer keeps the time length.
4. **Baselines** read raw states (`WindowDataset.state`), which look back only; the realised move
   (`outcome`) is for evaluation only. `imbalance_l1`'s cut-offs are the exact optimum of directional
   F1 on val: the best case of the rule on that metric, not on the trade utility. `persistence` says FLAT where no mid exists one horizon
   earlier (0.43 % of the train points at `W` = 1500).
5. **Definitions.** With `d = P(UP) − P(DOWN)` over the window `(t − L, t]`:
   - strength `m = mean(d)`, side `S = sign(m)`;
   - confidence-weighted agreement `|Σ d| / Σ |d|`;
   - agreement and opposition: the shares of votes for and against `S`.

   The decision takes the direction whose expected utility beats FLAT: UP if
   `1.1 P(UP) − 1.3 P(FLAT) − 3.5 P(DOWN) > 0`.
6. **Consistency and correctness are kept apart.** Agreement, duration and time open describe the
   predictions. Correctness is the label at the opening, once per cluster, so length earns nothing;
   the precision over every point a cluster is open shows one held while the market turned; the
   utility weighted by `|m|` punishes a confident, lasting error more.
7. **Shuffled-days null.** A day's predictions are scored with another day's labels at the same time
   of day. Persistence and the daily pattern stay, the link to what happened is cut. The days'
   volatility is cut too, so a model that only knows which days are busy gains precision; the hit
   rate (right among the signals followed by a move) looks at the direction alone.
8. **Stored**, so that none of this needs a model again: per variant and seed the time, block, label,
   realised change, raw logits and probabilities, and the model. `hft pilot-report` writes a further
   analysis beside the first for another `evaluation` section or a corrected `hft.eval`.
   The run directory also holds a copy of the source, which every process of the run imports.
9. **Further values (confirmed by the developer, 2026-12-15):** the gate reads the 5-minute scale and
   `p < 0.05` for every seed; interruptions of up to 60 s inside a true episode; 10 calibration
   bins; 10,000 bootstrap samples; 1,000 permutations.

## C. What the pilot cannot show

- **It compares configurations, not information alone.** The level stack sees 23 rows: 4.6 s at
  200 ms, 69 s at 3 s. At `W` = 7 that is more than the window, and much of what the kernels see is
  padding, so a weak B may be the architecture.
- **C may be undertrained** after 10,000 updates: its LSTM learns through 1,500 steps. A val curve
  still falling at the last epoch says so.
- **Small differences stay invisible:** 60 val days, 3 seeds.
- **It is no result** under `evaluation-protocol.md`: short training, sampled points, one use.
- **The choice costs val some independence,** as every choice made on it does; it is reported with
  the ablation.

## Measured

**Rehearsal** (2026-12-15, run `20261215T151339Z-707224`, `hft pilot-window --rehearse`, 60 s, real
data, uncommitted tree):

| | Training, samples/s | Val, points/s | Minutes a seed | Footprint |
|---|---|---|---|---|
| A | 13,339 | 36,238 | 4.4 | 7.6 GB |
| B | 66,954 | 115,702 | 1.5 | 6.5 GB |
| C | 1,070 | 3,164 | 45.1 | 14.3 GB |
| D | 13,157 | 38,282 | 4.3 | 7.7 GB |

Projected: 2.77 hours for three seeds. Memory pressure stayed normal.

## D. Validity review (2026-12-15)

The validity-reviewer read the uncommitted code and ran its own experiments on synthetic days.
Nothing critical. Confirmed: later prices, sizes and block ids change no earlier input, logit or
baseline state; a seed gives all four variants the same points, order and updates; compiled MPS,
plain MPS and the CPU agree to about 1e-6 at `W` = 7, 100 and 1500; the test split is unreachable; a
FLAT-only, a merely persistent or a volatility-only model cannot pass the gate.

| Finding | Resolution |
|---|---|
| W1 the verdict ignores seed noise: with no true difference it fired in 7–23 % of cases, more with a larger seed spread | **Decided (developer):** a verdict also needs the t-interval over the seeds' means to exclude zero (`comparison.seed_noise`); about 4–10 % then. Both intervals are in the report |
| W2 "clusters beat the null" passes for a model that only knows which days are busy | **Decided (developer):** the hit rate must beat the null too (`gate.null_metrics`); all p-values are in the report |
| W3 "beats the baselines" on trade utility is nearly empty: rules that never abstain lose to anyone who stays silent | **Decided (developer):** the signals must also be more precise than as many of each baseline's strongest points, for every seed (`gate.equal_coverage`) |
| W4 an edit during the run could give later variants other code, without a trace | Fixed: the run copies the source and every process imports the copy; the analysis records the commit and is keyed by `hft.eval` too |
| W5 15 of 24 mutants survived the tests | Fixed: tests for equal weights and batches, the direction of every pair, each gate condition alone, the stored model's logits, the null's other day and time of day, unlabelled points in clusters, the held span, the bootstrap's blocks, the LSTM's last step, the snapshot |
| S1 the decision counts missed moves, the trade utility does not: it signals from 54.2 % where the trade utility breaks even at 56.5 % | Kept: the gate is the stricter of the two |
| S2 "episodes found" rewards a side held all day | Fixed: its own p-value; a cluster that ended before the episode no longer counts |
| S3, S4, S6 wording and missing columns of the report | Fixed: the interaction in words, the net-bps caveat, predicted class shares, the spread across days |
| S5 the run record omitted the embargo day's statistics | Fixed |
| S7 one non-finite loss ends the run | Kept: finished seeds can be analysed with `hft pilot-report` |
| S8 the first 2 s of a longer gap are marked unusable afterwards | Recorded; tiny, existing code (`hft.features.grid`), for phase 8 |
| S9 many pairs and metrics | The report names D − A on the log-loss as the question; the rest describes |

The interval over days is itself somewhat narrow: it misses 8 % of the time for independent days
and 13–21 % for strongly dependent ones, not 5 %.

## E. Result (2026-12-15)

Run `20261215T155114Z-d45fdc`, commit `7cecdac`, clean tree, three complete seeds in 3 h 2 min,
analysis `46e7032323b1`. Val only: 60 days, 506,628 labelled points. Means over the seeds:

| | Log-loss | AUC move | AUC direction | Signals | Success gate |
|---|---|---|---|---|---|
| A: 20 s at 200 ms | 0.4266 | 0.755 | 0.514 | none | not passed |
| B: 18 s at 3 s | 0.4456 | 0.724 | 0.511 | none | not passed |
| C: 5 min at 200 ms | 0.4145 | 0.778 | 0.527 | none | not passed |
| D: 5 min at 3 s | 0.4298 | 0.763 | 0.518 | none | not passed |
| `majority` (train frequencies) | 0.4776 | – | – | none | – |

| Log-loss, first minus second | Difference | 95 %, days | 95 %, seeds | Verdict |
|---|---|---|---|---|
| **D − A** (the fixed question) | +0.0030 | −0.0029 … 0.0101 | −0.0074 … 0.0134 | inconclusive |
| C − A: lookback at 200 ms | −0.0122 | −0.0149 … −0.0097 | −0.0221 … −0.0023 | C better |
| D − B: lookback at 3 s | −0.0159 | −0.0215 … −0.0097 | −0.0275 … −0.0044 | D better |
| B − A: resolution at 20 s | +0.0189 | 0.0157 … 0.0224 | 0.0172 … 0.0206 | A better |
| D − C: resolution at 5 min | +0.0152 | 0.0096 … 0.0219 | 0.0127 … 0.0178 | C better |
| Interaction | +0.0037 | −0.0021 … 0.0087 | −0.0005 … 0.0078 | inconclusive |

1. **The question stays open, its parts do not:** a longer lookback helps at either resolution and a
   coarser resolution hurts at either lookback, by similar amounts, so D and A end up level.
2. **The gain is about whether the price moves, not where.** The log-loss is the sum of a move part
   (FLAT or not) and a direction part (UP or DOWN, given a move). Ad-hoc, from the stored predictions:

   | Seeds 0, 1, 2 | Move part | Direction part (a coin: 0.0886) |
   |---|---|---|
   | A | 0.3393, 0.3432, 0.3312 | 0.0890, 0.0884, 0.0886 |
   | C | 0.3275, 0.3272, 0.3230 | 0.0887, 0.0884, 0.0887 |

   The direction part of C − A is at most 0.0004 in every seed. `obi_l1` alone orders the direction
   as well as any variant (AUC 0.529 on the same points). The higher direction AUC of C in the table
   (0.527 against 0.514) is not shown either: within a day C − A is +0.006, +0.005 and −0.006 by seed.
3. **No variant gave a signal.** The highest probability of UP or DOWN was 0.41; the utility breaks
   even near 0.57. Before costs, always taking the likelier side gives +0.13 bps a point (A) and
   +0.27 (C); always buying gave +0.34. The most confident 1 % give 2.1 to 6.2 bps (A) and 3.5 to
   7.8 (C), mostly on the long side, against a fee of 20.
4. **Not excluded:** that longer training would find a direction. Val log-loss was level after the
   first epoch, and nothing pointed that way.
5. **Cost:** C trains at about 980 samples/s against 10,300 for A. Its footprint reached 22.3 GB,
   not the 14.3 GB of the rehearsal, with brief critical memory pressure and 5.6 GB of swap: a
   rehearsal of 60 steps underestimates the memory of a long run.

**Follow-up evidence from train days** (ad-hoc, 2026-12-15; every third train day, 151 days, a point
a second; how raw `obi_l1` orders the direction of the non-zero moves, within a day, and what its
strongest 1 % of points earn before costs; mean ± 1.96 standard errors over days):

| Horizon | Direction AUC | Gross, bps |
|---|---|---|
| 5 s | 0.729 ± 0.011 | 0.76 ± 0.03 |
| 10 s | 0.669 ± 0.011 | 0.84 ± 0.03 |
| 30 s | 0.591 ± 0.008 | 0.89 ± 0.04 |
| 1 min | 0.556 ± 0.005 | 0.89 ± 0.05 |
| 2 min | 0.536 ± 0.003 | 0.87 ± 0.07 |
| 5 min | 0.522 ± 0.002 | 0.82 ± 0.11 |
| 10 min | 0.515 ± 0.002 | 0.71 ± 0.16 |

The signal is worth just under 1 bp at every horizon: it is spent within seconds, and what follows
only adds noise. `obi_l10` behaves the same; the order flow of the last 1 and 20 s is weaker.

**What follows:** the horizon is examined before the ablation, and clusters are judged on a relative
scale, because the absolute vote of A8 was never reached for long (ADR 0007). The ablation's window
(20) and budget are not decided yet.

**Afterwards:** the horizon pilot ran (ADR 0007 E), and on 2026-12-16 the project moved to another
market (ADR 0008). The ablation is not run on this data, so its window and budget stay undecided.

## Consequences

- No pipeline stage and no cache key changes.
- The pilot needs a training loop, stored predictions and the metrics, which phase 7 planned; they are
  built here (`hft.train.loop`, `hft.eval`) and phase 7 extends them. Early stopping, resume and the
  final evaluation stay in phase 7.
- The ablation's window, stride, epochs, batch size and number of seeds are decided after the pilot
  from these timings. Claude's proposal for `W` = 100: stride 100, at most 10 epochs, about 38–40
  hours for 65 runs.

## Rejected

- **Writing normalised inputs or whole windows to disk to train faster.** The GPU is the limit, not
  the data path or the memory, and the windows of one epoch at `W` = 100 and stride 5 are about
  620 GB.
- **A cost-weighted training loss.** It would distort the probabilities and tie every model to one
  matrix.
- **Rewarding the length of a cluster,** joining clusters afterwards, or dating them back to their
  first vote: each uses later predictions or pays for persistence.
