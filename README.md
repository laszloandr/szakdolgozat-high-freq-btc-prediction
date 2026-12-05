# High-frequency BTC-USDT direction prediction (DeepLOB)

Thesis project. It predicts the short-term direction of the BTC-USDT mid price (down / flat / up) from
Binance limit-order-book snapshots, using a DeepLOB-style CNN + Inception + LSTM network. A simple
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

The pipeline is being rebuilt as a tested, reproducible local package. Plan and progress:
[`docs/project/implementation-plan.md`](docs/project/implementation-plan.md). Setup instructions will
be added once the package exists (phase 1). Until then, nothing in this repository is meant to be run.

## Where things are

| Path | Content |
|---|---|
| `docs/project/` | Requirements, data contract, evaluation protocol, known defects, plan |
| `*.py`, `*.ipynb` in the root | The original pipeline. It is moved into the new package phase by phase (`docs/project/file-map.md`). |
| `README/` | The original thesis notes. Outdated: they describe a WSL/RAPIDS/CUDA setup and the invalid results. |
| `legacy/` | Old reference code. Old checkpoints and reports are kept here locally only, not in git. |

The original README and every original file are available at commit `490027e`
(`git show 490027e:README.MD`).
