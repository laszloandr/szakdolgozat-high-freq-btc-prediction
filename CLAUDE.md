# High-frequency BTC-USDT direction prediction

Thesis project. It classifies the forward return of the BTC-USDT mid price (DOWN / FLAT / UP) from
Binance limit-order-book snapshots. It compares a DeepLOB network against simple baselines and checks
the signal in a backtest that includes costs. A result is a set of metrics produced under
`docs/project/evaluation-protocol.md`; nothing else counts.

This project follows the lightweight data science framework in `.claude/` (see `.claude/README.md`).

**State.** Refactoring in progress (`docs/project/implementation-plan.md`). The root `*.py` and
`*.ipynb` files are the original, defective pipeline. They are moved into `src/hft/` phase by phase
(`docs/project/file-map.md`). Old metrics are invalid and are never used as targets or sanity checks.

## Use case

- **Kinds of computation:** data quality checks, causal feature engineering, supervised
  classification (DeepLOB plus baselines), backtest simulation.
- **How results are judged:** per-split and per-day classification metrics next to the baselines;
  backtest P&L net of fees, spread and latency against buy-and-hold
  (`docs/project/evaluation-protocol.md`).
- **Machine limits:** one MacBook (Apple Silicon, 24 GB). Native PyTorch on MPS or CPU, no CUDA.
  Process at most one day of data in memory at a time.

## Stages

| Stage | Status | Notes |
|---|---|---|
| Ingestion | planned (phase 2) | `hft ingest`, one UTC day per request; the user runs bulk downloads |
| Quality validation | planned (phase 2) | per-day quality gate and gap mask |
| Transformation | planned (phases 3–4) | causal per-day normalisation; labels from raw mid |
| Algorithm execution | planned (phases 6–7) | `Forecaster` interface, baselines, DeepLOB |
| Evaluation | planned (phases 7–8) | metrics per day; cost-aware backtest |
| Analysis and visualisation | planned (phase 9) | reports built from run artifacts |

## Toolchain

These are chosen in `docs/project/`. Dependencies are added in the phase that first uses them
(polars from phase 2, plotly from phase 9).

| Concern | Choice | Reason |
|---|---|---|
| Language and runtime | Python 3.14 | every planned package ships Apple Silicon wheels for it; supported until 2030 (decision 7) |
| CLI | argparse (standard library) | no extra dependency for a handful of subcommands |
| Environment and dependencies | uv + `uv.lock` | the lock file pins the environment, with no container (requirements D7 and M2) |
| Data handling | polars (lazy scans) | stays within the memory budget one day at a time (M1); replaces pandas/cuDF |
| Configuration | pydantic + YAML | the whole config is validated before any stage runs (R7) |
| Modelling | PyTorch, float32 | the existing DeepLOB; MPS on Apple Silicon (M2) |
| Storage of inputs and artifacts | Parquet (raw, zstd), `.npy` memmap caches, under `$HFT_DATA_ROOT` | immutable raw store; cheap per-day caches (`docs/project/data-contract.md`) |
| Testing | pytest; `slow` marker for real-data tests | the fast suite runs on synthetic data |
| Formatting and linting | ruff | one tool for both |
| Run tracking | plain run directories (`manifest.json`, `metrics.json`, `run.log`) | MLflow is deferred (decision 5) |

## Commands

The pipeline has no real stages yet. They are added from phase 2 onward.

| Task | Command |
|---|---|
| Set up the environment | `uv sync` (Python 3.14, macOS arm64 only: `[tool.uv] environments`) |
| Fast check (lint + fast tests) | `./scripts/check` |
| All tests | `uv run pytest` |
| Run the whole pipeline | `uv run hft run --config configs/<name>.yaml` |
| Run one step / a section | `uv run hft run --config … --from <stage> --to <stage>` |
| List, show, compare runs | `uv run hft runs list`, `… runs show <id>`, `… runs diff <a> <b>` |

## Locations

| What | Where |
|---|---|
| Code | `src/hft/` (runner in `src/hft/runner/`, stage list in `src/hft/pipeline.py`) |
| Tests | `tests/` (shared helpers in `tests/helpers.py`) |
| Configuration | `configs/` (`smoke.yaml`: no real data, `data_root: .smoke`) |
| Input data (immutable) | `$HFT_DATA_ROOT/raw/`, outside the repo and outside cloud-synced folders |
| Stored intermediate results | `$HFT_DATA_ROOT/features/`, `$HFT_DATA_ROOT/labels/` |
| Runs | `$HFT_DATA_ROOT/runs/<run_id>/` |
| Notebooks | viewers over finished runs only, committed without outputs |
| Old reference code and artifacts | `legacy/` (artifacts there are local only and ignored by git) |

## Project rules

- `received_time` is the only clock; `origin_time` is informational (`docs/project/data-contract.md`).
- Normalisation statistics for day D come only from days before D (D1).
- Labels come from raw Float64 mid over a time horizon. They never come from features (D2, D15).
- Windows and horizons never span a gap (D3).
- Splits are by date with an embargo. Only `hft eval --final` may read the test split (D4).
- Predictions carry their own timestamps; nothing is aligned by position (D14).
- The backtest buys at the ask, sells at the bid, and includes fees and latency; there is no
  end-of-day close (D6).
- Nothing under `legacy/` is imported or used as a reference value.
- A stage declares its config sections, inputs and code packages; it never sets up its own logging,
  paths or run bookkeeping (`src/hft/runner/stage.py`).
- `tests/test_hygiene.py` forbids CUDA, cuDF, CuPy, pandas, float16, AMP, `input()`, global warning
  filters, swallowed exceptions and hard-coded data paths in `src/`.
- The user runs anything that needs lakeapi credentials or takes hours (`docs/project/refactor-plan.md`).
- Refactor rules and the definition of done: `docs/project/refactor-plan.md`,
  `docs/project/implementation-plan.md` §4.12.

## Documentation

- `docs/project/implementation-plan.md`: phases, dependencies, risks, acceptance criteria, decisions
- `docs/project/known-defects.md`: defects D1–D18 with required behaviour and acceptance tests
- `docs/project/discovery-report.md`: verified review of the original code at `490027e`
- `docs/project/local-pipeline-requirements.md`: what the pipeline must do, and what it deliberately
  does not do
- `docs/project/data-contract.md`, `docs/project/data-download.md`: storage, schema, loader, ingest
- `docs/project/evaluation-protocol.md`: splits, labels, metrics, baselines, backtest rules
- `docs/project/file-map.md`: which original file becomes which module

## Decisions that belong to the developer

Open decisions are listed in `docs/project/implementation-plan.md` §6. Among them:
- data root for real data (needed in phase 2);
- data range and split dates; warm-up days; gap threshold;
- horizon, threshold, window, depth and stride;
- the DeepLOB input layout and LSTM dropout;
- batch size;
- fee, latency and sizing;
- MLflow;
- the `trades` table.

Configuration values are never chosen in code (`.claude/rules/config.md`).
