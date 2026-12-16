# High-frequency BTC-USDT direction prediction

Thesis project. It classifies the forward return of the BTC-USDT mid price (DOWN / FLAT / UP) from
Bybit spot limit-order-book data (BTCUSDT; until 2026-12 the project used Binance data from lakeapi,
which is gone and not comparable). It compares a DeepLOB network against simple baselines and checks
the signal in a backtest that includes costs. A result is a set of metrics produced under
`docs/project/evaluation-protocol.md`; nothing else counts.

**Change of direction (2026-12-16, ADR 0008 and 0009).** New work uses **Bybit's linear perpetual**
(BTCUSDT, long and short, 11 bps a taker round trip) on a **1-second grid**, with a trading horizon of 5
to 10 minutes. The Bybit spot experiments stop. The ingest, features and label evidence support it
(`configs/bybit-perp-btcusdt.yaml`, branch `refactor/bybit-perpetual`); the full ingest has not run yet.
Next: the ingest (the developer starts it), a quality report with a validity review, trades, then the
steps K1–K6 of ADR 0009 E: simple models first, a network only if they show a direction signal. Numbers
and values below are from Bybit spot unless they say otherwise.

This project follows the lightweight data science framework in `.claude/` (see `.claude/README.md`).

**State.** Refactoring in progress (`docs/project/implementation-plan.md`): phases 0–5 done (PRs
#1–#7, the last merged 2026-12-15). Phase 5 (ADR 0005) built `WindowDataset`: valid windows,
decision-19 sampling, the causal z-score, the embargo and test guards; training reads chunks of 64
preloaded train days (A8), normalises each chunk's rows once (A10) and prepares batches on threads
(A9), bitwise the same samples for any thread count. At `W` = 1500 a train epoch's data path takes
13 minutes inline and 4 minutes on 4 threads (run `20261214T232441Z-b26595`); the config holds 4
threads and queue depth 8 as phase 6's starting values. Phase 6 is on
`refactor/phase-6-models`, not merged (ADR 0006): DeepLOB, the baselines, the window pilot and the asymmetric,
clustered evaluation are built. Both pilots have run: the window pilot (`20261215T155114Z-d45fdc`,
ADR 0006 E) and the horizon pilot (`20261215T211821Z-08b7c2`, ADR 0007 E). DeepLOB tells when the price
moves, hardly where; no horizon from 10 s to 10 minutes shows it better than the simple signals, and
nothing comes near the 20 bps fee. Phase 6 stopped there, before the ablation.
The root `*.py` and `*.ipynb` files are the original, defective pipeline. They are moved into
`src/hft/` phase by phase (`docs/project/file-map.md`). Old metrics are invalid and are never used
as targets or sanity checks.

## Use case

- **Kinds of computation:** data quality checks, causal feature engineering, supervised
  classification (DeepLOB plus baselines), backtest simulation.
- **How results are judged:** per-split and per-day classification metrics next to the baselines;
  backtest P&L net of fees, spread and latency against buy-and-hold
  (`docs/project/evaluation-protocol.md`).
- **Machine limits:** one MacBook (Apple Silicon, 24 GB). Native PyTorch on MPS or CPU, no CUDA.
  Process at most one day of the order book store in memory at a time; training holds one chunk
  of 64 days of the feature cache (about 5 GB, ADR 0005 A8).

## Stages

| Stage | Status | Notes |
|---|---|---|
| Ingestion | built (phase 2) | `hft ingest`: Bybit archive, per day download → convert → verify → cleanup; full period ingested 2026-12-06 (583 days, ADR 0001) |
| Quality validation | built (phases 2–3) | per-day integrity checks (warn/fail) and sequence validity in the ingest; block ids from gaps, `segment` and `valid` (`hft.data.gaps`) |
| Transformation | features built (phase 3), labels built (phase 4) | `features` stage: 200 ms as-of grid cache, per-message OFI and interval aggregates, per-day statistics for every representation; `feature_report` stage: regime and σ evidence from train days; representations and the z-score are applied when samples are read (phase 5); `label_report` stage: horizon and threshold evidence from train days; `labels` stage: labels from raw mid in integer half-ticks, 10 minutes and 20 bps (ADR 0003 A6); `hft.datasets.windows.WindowDataset`: valid windows, decision-19 sampling, representation and z-score once per row of a loaded chunk (A10), chunked training order and threaded batch preparation (phase 5, ADR 0005) |
| Algorithm execution | models and pilots built (phase 6); the full trainer is not | `hft.models`: DeepLOB, four baselines, `DataSpec`; `hft.train`: the epoch loop and the window pilot (ADR 0006); the full trainer in phase 7 |
| Evaluation | partly built (phases 6–8) | `hft.eval`: point metrics, asymmetric utility, selective prediction, directional clusters, paired comparison over days, from stored predictions; `eval --final` in phase 7, cost-aware backtest in phase 8 |
| Analysis and visualisation | planned (phase 9) | reports built from run artifacts |

## Toolchain

These are chosen in `docs/project/`. Dependencies are added in the phase that first uses them
(polars and pyarrow from phase 2, plotly from phase 9).

| Concern | Choice | Reason |
|---|---|---|
| Language and runtime | Python 3.14 | every planned package ships Apple Silicon wheels for it; supported until 2030 (decision 7) |
| CLI | argparse (standard library) | no extra dependency for a handful of subcommands |
| Environment and dependencies | uv + `uv.lock` | the lock file pins the environment, with no container (requirements D7 and M2) |
| Data handling | polars (lazy scans) | stays within the memory budget one day at a time (M1); replaces pandas/cuDF |
| Configuration | pydantic + YAML | the whole config is validated before any stage runs (R7) |
| Modelling | PyTorch, float32 | the existing DeepLOB; MPS on Apple Silicon (M2) |
| Storage of inputs and artifacts | Parquet (zstd, written with pyarrow row groups), `.npy` memmap caches, under `run.data_root` | immutable per-day store written in bounded memory; cheap per-day caches (`docs/project/data-contract.md`) |
| Testing | pytest; `slow` marker for real-data tests | the fast suite runs on synthetic data |
| Formatting and linting | ruff | one tool for both |
| Run tracking | plain run directories (`manifest.json`, `metrics.json`, `run.log`) | MLflow is deferred (decision 5) |

## Commands

`hft run` runs `features → feature_report → label_report → labels`; later phases append their stages
(`src/hft/pipeline.py`).

| Task | Command |
|---|---|
| Set up the environment | `uv sync` (Python 3.14, macOS arm64 only: `[tool.uv] environments`) |
| Fast check (lint + fast tests) | `./scripts/check` |
| All tests | `uv run pytest` |
| Run the whole pipeline | `uv run hft run --config configs/<name>.yaml` (perpetual: add `--to label_report` until `labels` is decided) |
| Smoke run (synthetic days, seconds) | `./scripts/smoke` |
| Run one step / a section | `uv run hft run --config … --from <stage> --to <stage>` |
| List, show, compare runs | `uv run hft runs list --config …`, `… runs show <id> --config …`, `… runs diff <a> <b> --config …` |
| Data-path throughput (minutes; a tracked run) | `uv run hft bench-data --config configs/bybit-spot-btcusdt.yaml` |
| Chunked-shuffle measurement (hours with the full matrix; the user runs it) | `uv run hft bench-chunks --config configs/bybit-spot-btcusdt.yaml` |
| Thread measurement of batch preparation (about 50 minutes at `W` = 1500; the user runs it) | `uv run hft bench-threads --config configs/bybit-spot-btcusdt.yaml` |
| Time the window pilot (a minute) | `uv run hft pilot-window --rehearse --config configs/bybit-spot-btcusdt.yaml` |
| Window pilot (about 2.8 hours; the user runs it) | `caffeinate -i uv run hft pilot-window --config configs/bybit-spot-btcusdt.yaml` |
| Time the horizon pilot (2 minutes) | `uv run hft pilot-horizon --rehearse --config configs/bybit-spot-btcusdt.yaml` |
| Horizon pilot (about 1 h 45 min; the user runs it) | `caffeinate -i uv run hft pilot-horizon --config configs/bybit-spot-btcusdt.yaml` |
| Analyse a pilot again without training | `uv run hft pilot-report <run_id> --config …` |
| Ingest the order book (about 9 hours; the user runs it) | `caffeinate -i uv run hft ingest run --config configs/bybit-perp-btcusdt.yaml` |
| Ingest one component | `uv run hft ingest download\|convert\|verify --config … --date D`, `… cleanup [--date D] [--dry-run]` |
| Per-day ingest status | `uv run hft ingest report --config …` |

## Locations

| What | Where |
|---|---|
| Code | `src/hft/` (runner in `src/hft/runner/`, stage list in `src/hft/pipeline.py`, one config section per module in `src/hft/sections/`) |
| Tests | `tests/` (shared helpers in `tests/helpers.py`; synthetic book days in `tests/book_factory.py`) |
| Configuration | `configs/` (`smoke.yaml`: synthetic days written by `scripts/smoke`, `data_root: .smoke`) |
| Input data (immutable) | `<data_root>/lob/bybit-linear-BTCUSDT/` (`~/hft-data`; of spot only `_manifest` is kept), outside the repo and outside cloud-synced folders |
| Raw archive files (transient) | `ingest.raw_dir` (`~/data/lob-raw-perp`; never shared with spot, the file names are the same); deleted once their day is verified |
| Stored intermediate results | `<data_root>/cache/<stage>/<key>/` (for example the feature cache, about 45 GiB (48 GB) for the full period, 47 columns) |
| Runs | `<data_root>/runs/<run_id>/` |
| Notebooks | viewers over finished runs only, committed without outputs |
| Old reference code and artifacts | `legacy/` (artifacts there are local only and ignored by git) |

## Project rules

- `ts` (Bybit push time) is the only clock; `cts` is informational (`docs/project/data-contract.md`).
- Rows with `valid = false` are never used as inputs or labels; a window or horizon never crosses a
  `segment` boundary (Bybit service restart or resync).
- Normalisation statistics for day D come only from days before D (D1).
- Labels come from the raw mid (exact int64 half-ticks from the level-0 ticks; float input is
  refused, ADR 0003 C7) over a time horizon. They never come from features (D2, D15).
- Windows and horizons never span a gap (D3).
- Splits are by date with an embargo. Only `hft eval --final` may evaluate on the test split (D4);
  the causal feature cache and descriptive diagnostics cover every day, and no modelling choice uses
  them (`.claude/rules/data-separation.md`). Train (to 2026-07-31) contains both Bybit publication
  regimes; val (2026-08-02 – 09-30) and test (2026-10-02 – 12-04) lie in the 100 ms regime
  (ADR 0002 A12).
- Full-period diagnostics only describe the data. Every data-derived modelling choice comes from train
  and is judged on val (`.claude/rules/data-separation.md`).
- Predictions carry their own timestamps; nothing is aligned by position (D14).
- The backtest buys at the ask, sells at the bid, and includes fees and latency; there is no
  end-of-day close (D6).
- Nothing under `legacy/` is imported or used as a reference value.
- A stage declares its config sections, inputs and code packages; it never sets up its own logging,
  paths or run bookkeeping (`src/hft/runner/stage.py`).
- `tests/test_hygiene.py` forbids CUDA, cuDF, CuPy, pandas, float16, AMP, `input()`, global warning
  filters, swallowed exceptions and hard-coded data paths in `src/`.
- The user runs anything that takes hours, such as the full ingest (`docs/project/refactor-plan.md`).
- Refactor rules and the definition of done: `docs/project/refactor-plan.md`,
  `docs/project/implementation-plan.md` §4.12.

## Documentation

- `docs/project/implementation-plan.md`: phases, dependencies, risks, acceptance criteria, decisions
- `docs/project/known-defects.md`: defects D1–D19 with required behaviour and acceptance tests
- `docs/project/discovery-report.md`: verified review of the original code at `490027e`
- `docs/project/local-pipeline-requirements.md`: what the pipeline must do, and what it deliberately
  does not do
- `docs/project/data-contract.md`, `docs/project/data-download.md`: storage, schema, loader, ingest
- `docs/project/bybit-format-notes.md`: the observed format of the Bybit archive
- `docs/project/adr/`: architecture decision records (0001: Bybit source and per-message store;
  0002: time grid, normalisation, input representations and the ablation framework;
  0003: labels, decision points and the threshold evidence; 0004: toolchain and process decisions; 0005: the windowed dataset, sample reading and the
  data-path measurement; 0006: the window pilot and the
  asymmetric, clustered evaluation; 0007: the horizon pilot, the simple signals and clusters on a
  relative scale; 0008: the move to a perpetual and second-based data; 0009: Bybit's linear perpetual on
  a 1-second grid, the roadmap K1–K6)
- `docs/project/evaluation-protocol.md`: splits, labels, metrics, baselines, backtest rules
- `docs/project/file-map.md`: which original file becomes which module
- `docs/project/modelling-logic.md`: the whole target flow from order book to result, step by step
- `docs/project/feature-storage.md`: what is persisted (store, feature cache) and the verified
  pipeline order
- `docs/notes/phase-N.md`: the developer's per-phase summaries for Obsidian, in Hungarian (the one
  exception to English repo files); they summarise the ADRs and runs and decide nothing

## Decisions that belong to the developer

All decisions are listed in `docs/project/implementation-plan.md` §6; those behind the features and
the experiments are also in ADR 0002, those behind the labels in ADR 0003, and the toolchain and
process decisions (1–3, 5, Python 3.14 of 7, the batch part of 10) in ADR 0004.

Decided so far:
- on 2026-12-05: data range, data root, clock and ingest gap threshold;
- on 2026-12-06: grid 200 ms, `k` = 5, depth 10, window gap threshold 2 s, window 100, train stride 5
  and the per-level input layout;
- on 2026-12-07: `norm_scope` per kind. Decisions 16–17 became requirements: three price and two
  volume representations, optional auxiliary features;
- on 2026-12-08:
  - the splits: train to 2026-07-31, val 08-02 – 09-30, test 10-02 – 12-04, one embargo day each;
  - the zero-σ rule, the edge rule and the feature storage (ADR 0002 A7–A12);
  - `update_count` and `book_age_ms` as diagnostics only; no special regime handling (21); σ floors
    at half the train-minimum rolling σ (ADR 0002 A16–A18);
  - windows inside one UTC day (6), the ablation protocol with directional F1 and 5 seeds (24), and
    the paper's DeepLOB with its temporal 4×1 convolutions, 16 filters and three-branch
    Inception (25, 25a) (ADR 0002 A13–A15);
  - horizon candidates 5 s – 15 min (18), evidence cost levels 2/5/10/20 bps, a fixed threshold in
    bps, and decision-point sampling with a per-epoch offset in training and every point in
    evaluation (19) (ADR 0003 A1–A4);
- on 2026-12-11: one scalar deep OFI auxiliary column, `net_ofi_deep` (CKS OFI over levels 1–9,
  summed; 26, ADR 0002 A19);
- on 2026-12-12: the σ floor of `net_ofi_deep`, 0.179 BTC (A18 rule); its ablation experiment E8
  and the feature-report evidence (ADR 0002 C2, C3); the label stages, storage and candidate
  thresholds (ADR 0003 C1–C7); the trading fee: Bybit spot taker, 0.1 % per side, 20 bps a round
  trip (11, ADR 0003 A5); a 5-minute window as the candidate (decided 2026-12-14) (20,
  ADR 0002 A20); at the phase-4 gate, horizon 10 minutes and threshold 20 bps, the round-trip fee (ADR 0003 A6);
  they may be revisited only after the ablation (ADR 0002 C4); every evaluated model reports the
  calibration of its probabilities (27, ADR 0002 A21); one module per config section, so a new
  section rebuilds no cache (28); the training offset is a seeded permutation per cycle of stride
  epochs (19 clarified); `W` = 100 in config (1500 since 2026-12-14); the six σ floors in config,
  rounded as recorded (ADR 0005 A1–A4);
- on 2026-12-13: one `dataset` config section and a global shuffle (29); the data-path measurement
  `hft bench-data` with its settings (30); the chunked-shuffle measurement `hft bench-chunks` with
  an 8 GB chunk-memory budget (31) (ADR 0005 A5–A7); from its full run, decision 29 amended:
  a chunked shuffle of 64 days a chunk, preloaded into RAM, no prefetch (ADR 0005 A8); batch
  preparation on 1/2/4/8 threads benchmarked in phase 5, asynchronous preparation in the phase-6
  timing and the phase-7 trainer; vectorise `read()` first if threads scale poorly; no
  free-threaded Python, no MPS preprocessing (32, ADR 0005 A9);
- on 2026-12-14: every row of a loaded chunk normalised once on the producer threads, a batch
  gathering its windows, instead of vectorising `read()` across days (ADR 0005 A10); the window of
  the ablation, `W` = 1500 (5 minutes; 20, ADR 0002 A20);
- on 2026-12-15: batch preparation on 4 threads with queue depth 8, phase 6's starting values
  (32, ADR 0005 A9); the window pilot before the ablation, four inputs of 20 s and 5 minutes at
  200 ms and 3 s (33, ADR 0006 A1–A6), which opens decision 20 again; the asymmetric utility, the
  directional clusters and the success gate (34, ADR 0006 A7–A9); after the window pilot, the
  horizon pilot before the ablation, against four simple signals and a logistic regression (35),
  and clusters on a relative scale (36) (ADR 0007);
- on 2026-12-16: a perpetual instead of spot and second-based data instead of the 200 ms grid (37); a
  trading horizon of 5 to 10 minutes, 10 s as a reference only (38) (ADR 0008); the same day, Bybit's
  linear perpetual instead of Binance, period, splits, 11 bps, 2 s gap threshold (37), trades before the
  first models (39), deletion of the spot data (40), the order K1–K6 (41) (ADR 0009).

Still open, for the new direction (ADR 0009, "Open"):
- threshold, and 5, 10 minutes or both (K1);
- window, stride, σ floors, utility weights, from the perpetual's train days;
- latency, sizing and funding (K4); the fee's confirmation in the developer's account.

Left open on the Bybit spot data; taken again when a step of the new direction needs them:
- the ablation's window (20), training stride (19), epochs and number of seeds;
- margin, confidence level and block length of the ablation's retention rule (24): deferred; the
  plan for E0 must ask for them before any ablation run;
- LSTM dropout, batch size;
- the confirmation of the thread count and queue depth by the phase-6 timing (32);
- latency, sizing and streak length (the fee is decided; 11, ADR 0003 D);
- MLflow: deferred (decision 5); reopen when comparing more than about 20 runs with `runs diff`
  becomes slow (plan §2.3);
- the training-period experiment R1 (ADR 0002 C1, awaits approval);
- the calibration bins (phase-7 plan) and, later, a confidence cut-off for trading and any
  recalibration (27);
- a volatility-scaled threshold, only if the per-day class spread calls for it (ADR 0003 D);
- the forensic check of the old trading result (4, optional).

Configuration values are never chosen in code (`.claude/rules/config.md`).
