# ADR 0009: Bybit's linear perpetual on a one-second grid

- **Status:** accepted, 2026-12-16 (the developer approved the exchange, then the plan with the values
  of section A). Replaces the exchange of ADR 0008 (A2). The other decisions of ADR 0008 stay:
  perpetual, second-based data, a horizon of 5 to 10 minutes.
- **Deciders:** the developer (decisions and values), Claude (measurements, design, wording).
- **Related:** ADR 0001 (ingest and store), ADR 0002 (grid, normalisation, splits), ADR 0003 (label
  evidence), ADR 0007 E (what the pilots showed), ADR 0008; `implementation-plan.md` §6 (decisions 11,
  12, 37–41).

## Context

ADR 0008 chose Binance for its fee and left the data source open. The only free order book by price level
found for Binance's perpetual is CryptoHFTData, a third party's recording. The developer objected that it
is noisy and incomplete, far worse than Bybit's own archive. The measurements agree (B).

## A. Decided (developer, 2026-12-16)

1. **Market:** Bybit's linear perpetual BTCUSDT, from Bybit's own archive. Long and short, taker on both
   sides.
2. **Period:** 2025-05-01 – 2026-12-14, 593 days, 10 levels per side. The archive reaches back to at
   least 2023-01-18.
3. **Store:** one row per message (about every 100 ms), as on spot. The model's grid is 1,000 ms, from
   config, so another resolution needs no new download.
4. **Splits:** warm-up 2025-05-01 – 05-05, train 2025-05-06 – 2026-07-31 (452 days), val 2026-08-02 –
   09-30, test 2026-10-02 – 12-14, one embargo day each. The spot pilots already used the val days, so
   val results may be slightly optimistic. No model was ever evaluated on the test days.
5. **Cost:** 11 bps a round trip (0.055 % taker a side), without funding. The rate comes from a search
   result of Bybit's fee page; the developer confirms it in their account.
6. **Gap threshold:** 2 s, as on spot.
7. **Trades** are added before the first models (step K2): a store of their own, summed to buy and sell
   volume per second.
8. **The spot data is deleted** after the rehearsal (D).
9. **Roadmap** (E): simple models decide whether a network is trained at all.

## B. Evidence

**The same days on both exchanges** (share of the day's one-second points that have a 10-minute label;
the days were chosen because they are problem days):

| Day | Binance, CryptoHFTData | Bybit perpetual |
|---|---|---|
| 2025-08-20 | 96.4 % | 99.3 % |
| 2025-10-10 | 77.9 % | 99.3 % |
| 2025-10-14 | 95.6 % | 98.6 % |
| 2026-04-05 | almost none | 99.3 % |
| 2026-05-27 | 24.9 % | 99.3 % |
| 2026-10-14 | 85.7 % | 99.3 % |

Binance, besides: of 60 random hours 52 were clean, 6 had breaks and 2 were missing; from 2026-03-30 to
04-09 the book is missing in four stretches; messages arrive up to 45–60 s late; the push rate changed
from 100 to 52 to 26 ms; about 260 GB to download.

**Bybit's perpetual archive:**

- All 593 days are served, 126.1 GB of zips. 500 levels per side before 2025-08-21 and 200 from that
  day on, which shows in the file name.
- 11 days were converted with the spot converter unchanged: no invalid row, no violation, and the closing
  snapshot matches on every day that has one (2025-05-01 has none). Days: 2025-05-01, 06-17, 08-20,
  08-21, 10-10, 10-14, 2026-03-19, 04-05, 05-27, 10-14, 12-13.
- **No publication switch:** the median step is 100 ms on all 11 days, on both sides of 2026-03-19, when
  spot switched. Full-period confirmation comes from the feature report.
- Two gaps above 2 s on these days: 10.3 s on 2025-10-14 and 10.7 s on 2025-06-17.
- **2025-08-21 starts at 02:14:17**, the day the depth changed: the first 2 h 14 min are missing, 9.3 % of
  the day. No ingest check reports this, because checks look at steps between rows; and the shares above
  count from the day's first row. The quality report after the full ingest must therefore compare each
  day's points with 86,400.
- 29–48 MB a day in the store, about 23 GB for the period; 34–81 s a day to convert.
- **Trades:** `https://public.bybit.com/trading/BTCUSDT/BTCUSDT<day>.csv.gz`, all 593 days, 41.9 GB,
  with price, size, aggressor side and a sub-millisecond time.
- **Funding** history from Bybit's public API, every 8 hours.

**What the fee asks for.** At 11 bps, in the busiest 1 % of the time by the past 30 minutes, a taker must
be right in about 68 % of the trades at 5 minutes and 63 % at 10 minutes (Binance 1-minute klines,
2025-07 – 2026-07; the same size of move when right and when wrong). The best simple signal on Bybit spot
was right in about 54 % of the moves (ADR 0007 E).

## C. Implementation

1. `ingest.market` accepts `linear`. `ingest.source_depth` is one number or a dated list. The store
   directory follows from the market: `lob/bybit-linear-BTCUSDT`.
2. **One module per exchange.** `hft.data.bybit` holds the address and file name, the message parser and
   the rules of the update ids. The reconstruction sees `hft.data.messages.Message` only. There is no
   registry and no base class, because there is no second exchange.
3. `feature_report.regime_switch` is optional. Without it both reports have one group, `all`.
4. The grid, the order flow, the normalisation, the labels and the dataset already took the resolution
   from config. They are unchanged.
5. `configs/bybit-perp-btcusdt.yaml` holds only what is decided. `labels`, `dataset`, `evaluation` and the
   pilots are missing, so a stage that needs one refuses to start.
6. The spot config keeps validating (tests), so old runs can be read and their stored predictions
   analysed again.
7. **Raw files of spot and perpetual have the same name** from 2025-08-21 on (`…_ob200.data.zip`). Each
   config therefore has its own `raw_dir`; a shared one would let a left-over spot day pass as a
   perpetual day.

## D. Deletion of the spot data

Deleted: the day files of `lob/bybit-spot-BTCUSDT`, `cache/features` and `cache/labels`. Kept: the spot
manifests (checksums of every raw file), `cache/feature_report`, `cache/label_report` and every run.

The pilots' stored predictions can still be analysed. Training on spot again would need a new download;
the manifests then show whether Bybit still serves the same files.

**Done 2026-12-16:** 583 day files (21 GB), two feature caches (90 GB) and eight label caches (1.9 GB);
224 GB are free. `hft pilot-report` on a copy of run `20261215T211821Z-08b7c2` without the market data
gives a byte-identical report. The real-data tests on spot now skip.

## Rehearsal (2026-12-16)

Four consecutive days, 2025-08-19 – 08-22, across the change of depth, in a scratch data root: ingest run
`20261216T133806Z-fc7a3c` (300 s, about 75 s a day) and pipeline run `20261216T134308Z-c82f2f` (download
to labels). Four days instead of three, because the splits need four parts; for that only, `norm_days` was
1, the embargo 0, and the labels 600 s and 11 bps. These values decide nothing.

- No invalid row, one segment a day, no warning, and the closing snapshot matches on all four days.
- As-of prices and 10-minute labels, computed again by separate code, are equal at every point.
- 15 MB a day in the feature cache: about 9 GB for the period.

## E. Roadmap

| Step | Question | Decided by |
|---|---|---|
| K1 | Which threshold at 5 and 10 minutes? | the developer, from train days |
| K2 | Is there a direction signal in simple models on book and trade flow? For "does it move", past volatility is the baseline | go or no-go: the developer |
| K3 | Does DeepLOB add anything **on the same inputs**? 3 seeds | only if K2 shows a signal |
| K4 | Is anything left after fee, spread, latency and funding? The entry filter starts with the volatility rule | the backtest |
| K5 | A reduced ablation | only if K2–K4 justify it |
| K6 | The final test, once | |

D21 is fixed before K2. If K2 shows no direction signal, work stops and the developer decides how the
thesis goes on; a cleanly measured negative result is a possible outcome.

## Rejected

- **Binance through CryptoHFTData:** B. The fee advantage is about 1 bps a round trip (10 against 11).
- **Resampling to one second in the store:** saves about 20 GB and makes every other resolution a new
  126 GB download.
- **A generic exchange interface:** nothing needs it yet (`.claude/rules/framework.md`).
- **Keeping the spot store:** no experiment is planned on it, and the 113 GB are needed.

## Open

- The threshold, and whether 5, 10 minutes or both are modelled (K1).
- Window, stride, σ floors, utility weights: set again from the perpetual's train days.
- Latency, sizing and the handling of funding (K4); confirmation of the fee.
