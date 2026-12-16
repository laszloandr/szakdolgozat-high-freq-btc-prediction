# High-frequency BTC-USDT direction prediction (DeepLOB)

Thesis project. It predicts the short-term direction of the BTC-USDT mid price (down / flat / up) from
Bybit spot limit-order-book data, using a DeepLOB-style CNN + Inception + LSTM network. A simple
trading simulation then checks whether the signal survives realistic execution.

## Status: being rebuilt

**The previously published results are invalid.** This covers the classification scores, the
confusion matrices and the trading performance (return, Sharpe, outperformance). A review of the code
found three independent defects, each of which invalidates them:

- The predictions passed to the trading simulation were in random order and carried the wrong
  timestamps.
- The labels were computed from z-scored prices instead of real prices, so their direction flips
  whenever the normalised price is negative.
- Each data file was normalised using statistics from its own later days.

Details and evidence: [`docs/project/discovery-report.md`](docs/project/discovery-report.md).

The data source has also changed: the old results used Binance data from lakeapi, which is no longer
available. The rebuilt pipeline uses Bybit's free historical order book archive, so nothing from before
is comparable.

**Since 2026-12-16 the project is moving on to Bybit's linear perpetual on a 1-second grid**
([ADR 0009](docs/project/adr/0009-bybit-linear-perpetual-on-a-one-second-grid.md), config
`configs/bybit-perp-btcusdt.yaml`). The ingest and the features support it; no model has run on it yet.
The results so far are from Bybit spot.

The pipeline is being rebuilt as a tested, reproducible local package (`src/hft/`). Plan and progress:
[`docs/project/implementation-plan.md`](docs/project/implementation-plan.md). The package so far
contains the configuration, the stage runner, run records, the order book ingest (`hft ingest`) and
the causal feature stages on a 200 ms grid (`features`, `feature_report`) and the label stages
(`label_report`, `labels`: 10-minute horizon, 20 bps threshold) and the windowed dataset that
reads samples from them (`hft.datasets.windows`, with `hft bench-data` for its throughput), DeepLOB
with simple baselines, and two pilots on validation data (`hft pilot-window`, `hft pilot-horizon`). The original root scripts are not meant to be run.

## Setup

Needs macOS on Apple Silicon and [uv](https://docs.astral.sh/uv/) (`brew install uv`).

```bash
uv sync                                          # Python 3.14 and the locked dependencies
./scripts/check                                  # lint, format check, fast tests
./scripts/smoke                                  # end-to-end smoke run on synthetic days
uv run hft runs list --config configs/smoke.yaml
```

Every run writes a record (`manifest.json`, `config.yaml`, `run.log`) under the `data_root` set in
its config file; the smoke config uses `.smoke/`, which is ignored by git.

## Where things are

| Path | Content |
|---|---|
| `docs/project/` | Requirements, data contract, evaluation protocol, known defects, plan |
| `*.py`, `*.ipynb` in the root | The original pipeline. It is moved into the new package phase by phase (`docs/project/file-map.md`). |
| `README/` | The original thesis notes. Outdated: they describe the lakeapi/Binance data, a WSL/RAPIDS/CUDA setup, the original DeepLOB variant (see ADR 0002 A15) and the invalid results. Checked or deleted in phase 10. |
| `legacy/` | Old reference code. Old checkpoints and reports are kept here locally only, not in git. |

The original README and every original file are available at commit `490027e`
(`git show 490027e:README.MD`).
