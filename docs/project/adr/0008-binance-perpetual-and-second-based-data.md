# ADR 0008: Binance perpetual and second-based data

- **Status:** the direction (section A) is decided, 2026-12-16. Everything in section C is open.
  Nothing is built, configured or downloaded.
- **Superseded in part the same day (ADR 0009):** the exchange (A2) becomes Bybit, and section C is
  answered there. A1 and A3–A5 stay. Section B stays as the record of Binance's archive.
- **Deciders:** the developer (the change and its reason), Claude (archive check, wording).
- **Related:** ADR 0001 (Bybit spot source), ADR 0002 A1 (200 ms grid), ADR 0003 A5–A6 (fee,
  horizon, threshold), ADR 0006 E and ADR 0007 E (the pilots); `implementation-plan.md` §6
  (decisions 37 and 38, and 7, 11–13, 18–20, 24).

## Context

1. The round-trip fee on Bybit spot is 20 bps (ADR 0003 A5). Both pilots ended far below it: the
   strongest 1 % of the signals earn at most about 2.5 bps before costs at any horizon from 10 s to
   10 minutes (ADR 0007 E).
2. What the order book says about the direction fades within a minute or two, while the developer
   wants to trade 5–10 minutes ahead (A4).
3. On 2026-12-12 the perpetual market was rejected as "another market, with a basis to the spot price
   and funding payments" (ADR 0003 A5), because the data was spot. That reason goes away when the
   data comes from the perpetual itself; basis and funding become things to model or to state.

## A. Decided (developer, 2026-12-16)

1. **The market becomes the perpetual future.** Spot is dropped.
2. **The exchange becomes Binance.** Reason: lower fees.
3. **The 200 ms granularity is dropped for second-based data.**
4. **The trading horizon is at least 5 minutes, ideally 10** (stated the same day, before 1–3). The
   objective is not moved to a shorter horizon because shorter ones are easier to predict; 10 s is a
   reference only. The change of market did not withdraw this.
5. **The Bybit spot experiments stop here.** The 5/10-minute pilot and the 10-second experiment that
   were being designed are not run (ADR 0007 F), and neither is the ablation E0–E8 on this data.

## B. What Binance's public archive holds (observed 2026-12-16)

`data.binance.vision`, USDⓈ-M futures, BTCUSDT, daily files; listings plus one sample day
(2026-12-14) of three types. An observation, not a decision. Other sources were not looked at.

| Data | Period | Content |
|---|---|---|
| `aggTrades` | 2019-12-31 – 2026-12-15 | every aggregated trade: price, quantity, time in ms, `is_buyer_maker` (the aggressor side); 2.27 million rows and 27 MB zipped on the sample day |
| `trades` | 2019-09-08 – 2026-12-14 | single trades |
| `bookDepth` | 2023-01-01 – 2026-12-15 | about every 30 s: the summed depth within 0.2, 1, 2, 3, 4 and 5 % of the price per side. **No price levels** |
| `bookTicker` | 2023-05-16 – **2024-03-30** | by its name the best bid and ask (not opened); about 88 MB zipped a day; ended |
| `metrics` | 2020-09-01 – 2026-12-15 | every 5 minutes: open interest, long/short ratios, taker volume ratio |
| `klines`, `markPriceKlines`, `indexPriceKlines`, `premiumIndexKlines` | not checked | `klines` start at 1 minute; 1-second klines exist for spot only |

**Consequences to settle before any plan:**

- **There is no level-by-level order book of the perpetual in this archive.** DeepLOB reads 10 price
  levels per side (decision 25); its input does not exist there. Either the book comes from another
  source (paid, or recorded from now on), or the model and the thesis question change.
- **Second-based bars can be built from `aggTrades`**, for almost seven years, with traded volume and
  the aggressor side. That is the information the Bybit archive lacked (decision 12).
- **Without quotes there is no bid and ask.** The label (raw mid, D2), the execution rule (buy at the
  ask, sell at the bid, D6) and `imbalance_l1` need a replacement or a stated approximation.

**Fee.** Binance's FAQ and secondary sources give 0.02 % maker and 0.05 % taker per side for a regular
user, so about 10 bps a taker round trip against 20 on Bybit spot. The live fee table was not read:
the developer confirms the rate before it enters a config. Funding comes on top for a position that is
open at a funding time.

**What a lower fee changes, and what it does not.** On the Bybit train days, in the busiest 1 % of the
time, a taker at 10 bps would need the right direction in about 66 % of the trades at 5 minutes and
62 % at 10 minutes (83 % and 73 % at 20 bps; ADR 0007 E). The best simple signal, at its strongest,
was right in about 54 % of the moves (over the whole val period). Halving the fee helps, but does not by itself turn these signals into a profit.

## C. Open (developer)

| Question | What decides it |
|---|---|
| The data source: free trades and aggregates only, or an order book from elsewhere | the developer, after a check of sources, history and cost |
| With it: is DeepLOB still the model under test, and what is the thesis question | the source; the developer (and the thesis requirements) |
| "Second-based": 1 s bars, 1 s snapshots, or another step | the source; the developer |
| Contract: USDⓈ-M BTCUSDT is assumed here, not confirmed | the developer |
| Period and splits; whether the Bybit store and caches (about 113 GB) are kept | coverage of the source; the developer |
| Fee rate, taker or maker execution, funding, latency (decision 11) | the live fee table; the developer |
| Horizon (5 or 10 minutes, or both) and threshold | evidence from the new train days, as in ADR 0003 |

## D. What carries over

**Method, independent of the market:**

- the run record, the stage runner, the config sections and the cache keys;
- the rules against look-ahead: normalisation from earlier days only, labels from raw prices, no
  window or horizon across a gap, splits by date with an embargo, the closed test split;
- `hft.eval`: calibration, utility matrix, selective prediction, causal clusters, the shuffled-days null
  and paired comparison over days, all from stored predictions. The ranking flaw D21 is fixed
  before it is used again;
- the training loop and the pilots' approach: a cheap stage with simple models first.

**Bound to the Bybit spot book, to be decided again:** the ingest (ADR 0001), the 200 ms grid and
per-message order flow (ADR 0002 A1, B2–B4), depth and input layout (decisions 7, 8), σ floors, the
splits (A12), horizon, threshold and fee (ADR 0003 A5–A6), the utility weights, which were derived
from the 20 bps fee (decision 34), window and stride (19, 20), and the ablation E0–E8 (24).

**Results do not carry over.** Every number of ADR 0003, 0006 and 0007 describes Bybit spot. It may
suggest a hypothesis for the perpetual, not serve as evidence or as a target.

## Consequences

- `configs/`, the code and the data stay as they are until a plan for the new direction is approved.
- The next step is that plan (`/plan`): the source first, because every other question depends on it.
- ADR 0001–0007 stay as the record of what was built and measured on Bybit spot.
- Phase 6 is not closed: the ablation it prepared is not run, and the new plan says what becomes of
  phases 6–10.
