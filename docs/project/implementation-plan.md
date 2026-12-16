# Implementation plan

**Change of direction, 2026-12-16 (developer, decisions 37–41, ADR 0008 and 0009).** The project moves to
Bybit's linear perpetual on a 1-second grid, with a trading horizon of 5 to 10 minutes. The Bybit spot
experiments stop. Phases 0–5 stay as built; phases 6–10 below were planned for Bybit spot, and their
experiments are replaced by the steps K1–K6 (ADR 0009 E). Open decisions about the ablation on the spot
data (9, 10, 19, 20, 24, 32) are taken again when a step needs them.

| Step of the new direction | Status |
|---|---|
| Ingest for the linear market, optional publication switch, config (ADR 0009 C) | built 2026-12-16, branch `refactor/bybit-perpetual` |
| Rehearsal, download to labels | done 2026-12-16 on four days, no deviation (ADR 0009) |
| Deletion of the spot data (ADR 0009 D) | done 2026-12-16: 113 GB; manifests, reports and runs kept |
| Full ingest of 593 days | next; the developer runs it |
| Quality report and validity review | after the ingest |
| Trades (ADR 0009 A7) | after the ingest, before K2 |
| K1–K6 | not started |

Status:
- Approved on 2026-12-05.
- Decisions: see §6. Open: 4, 9, 10 (batch size, lr), 20 (open: the window pilot has run, 33), 11 (latency, sizing, streak length), 12, 24 (margin,
  confidence level, block length), 27 (confidence cut-off, recalibration), 32 (confirming the
  thread count and queue depth in the phase-6 timing). Decision 20 decided 2026-12-14: `W` = 1500;
  decision 32's starting values set 2026-12-15: 4 threads, queue depth 8.
- Phase 0 done (PR #1).
- Phase 1 done (PR #2).
- Phase 2 done (PR #3): the source changed from lakeapi (Binance) to Bybit's archive; ingest built
  and tested; full period ingested on 2026-12-06 (`adr/0001-bybit-order-book-store.md`).
  `hft.data.gaps` moves to phase 3.
- Phase 3 done (2026-12-08, PRs #4 and #5, merged):
  - built: `hft.data.gaps`, the `features` stage (grid cache, per-message OFI, per-day statistics)
    and the `feature_report` stage;
  - tested on synthetic days and on real days (a `slow` test);
  - full-period run `20261208T172304Z-d5cf15`: 583 days in 2 min 10 s, a 44 GiB cache;
  - the validity review found no look-ahead, and its findings are fixed;
  - every phase-3 decision is taken (ADR 0002 A1–A18).

- Phase 4 done (2026-12-12, PR #6, merged):
  - decisions 18 and 19, the evidence cost levels and the threshold form taken on 2026-12-08; ADR 0003
    section C approved on 2026-12-12 (`adr/0003-labels-decision-points-and-threshold-evidence.md`);
  - built: `hft.labels` (label function, `label_report` and `labels` stages), the `label_evidence`
    and `labels` config sections; until the gate, `hft run` ran `features → feature_report →
    label_report`; the `labels` stage joined at the gate (C1);
  - full-period run `20261212T120755Z-0554c0` (266 s, clean revision `0ffa3a7`): feature cache, feature report
    and the label evidence from 452 train days;
  - validity review done 2026-12-12: no critical findings; its two warnings (run on a dirty tree,
    test-split class counts in the label meta) and two suggestions (per-message re-indexing share,
    alignment fields in the label meta) are fixed;
  - gate passed 2026-12-12: horizon 600 s, threshold 20 bps, the round-trip fee (ADR 0003 A6;
    first set to 10 bps, raised the same day); revisited only after the ablation (ADR 0002 C4);
    label cache built by run `20261212T142835Z-c15ffe` (583 days, 242 MB); `hft run` runs
    `features → feature_report → label_report → labels`.
- Decision 26 (2026-12-11): a scalar deep OFI column, `net_ofi_deep` (ADR 0002 A19). It amends the
  phase-3 `features` stage on the phase-4 branch (Phase 3, "Amendment"). Built 2026-12-12; σ floor
  0.179 BTC; ablation experiment E8 (C2) and the feature-report evidence (C3) approved 2026-12-12.
- Phase 5 done (2026-12-15, PR #7, merged; branch `refactor/phase-5-windows`; plan approved
  2026-12-12/13, ADR 0005):
  - built: `hft.sections` (one module per config section; stage keys cover the declared sections'
    modules, not `hft.config`, decision 28), `hft.datasets.windows` (`WindowDataset`: valid decision
    points, the per-cycle offset permutation, global shuffle (for training superseded by A8),
    per-batch representation and z-score with σ floors), the `dataset` and `bench_data` config
    sections (decision 29), the embargo check,
    the test-split guard and `hft bench-data` (decision 30);
  - rebuilt 2026-12-13 by run `20261213T121138Z-492587` (294.5 s) under the new keys: every file
    of the four stage caches is byte-identical to the old ones (features `5976e1…`, labels
    `8b1926…`); the slow real-data tests pass (valid points equal a sliding-window count, batches
    equal a direct computation, no floor binds on a train day);
  - validity review 2026-12-13: no look-ahead, nothing critical; its five warnings and six
    suggestions are fixed or recorded (ADR 0005 C; D20 for phase 8);
  - measured 2026-12-13 by run `20261213T122541Z-a7bf66` (`hft bench-data`): at `W` = 100 the
    global shuffle is 49–54 times slower than time order; first-touch page faults of the memmaps
    set the limit (ADR 0005, Measured); the reviewer's re-check passed;
  - the chunked-shuffle measurement `hft bench-chunks` is built (decision 31, ADR 0005 A7); pilot
    run `20261213T153456Z-e0dee1` (`C` = 8); full run `20261213T161931Z-b26d32`, stopped by the
    developer after repetition 0;
  - decided 2026-12-13 (decision 29 amended, ADR 0005 A8): chunked shuffle with `preload`, 64 days
    a chunk, no prefetch;
  - decided 2026-12-13 (decision 32, ADR 0005 A9): a thread benchmark of batch preparation (1, 2,
    4, 8 threads) in phase 5; asynchronous preparation in the phase-6 timing and the phase-7
    trainer;
  - built 2026-12-14 (plan approved the same day): `dataset.train_chunk_days`,
    `WindowDataset.train_chunks`/`load_chunk`/`read(data=…)`, `hft.datasets.producer` and
    `hft bench-threads`; 469 fast and 9 slow tests pass; on the real train split 8 chunks of 56–57
    days, and a batch read from a loaded chunk equals the memmap batch byte for byte;
  - validity review of A8/A9 2026-12-14: no critical finding; its warning (data-only starvation
    is no scaling signal) and seven suggestions are fixed (ADR 0005 D); 478 fast and 9 slow tests
    pass;
  - measured 2026-12-14 by run `20261214T163504Z-576a6f` (`hft bench-threads`, the developer's):
    2 threads about 1.5×, 4 no further gain, 8 slower; the GIL was the limit at `W` = 100
    (ADR 0005, Thread measurement);
  - decided 2026-12-14 (developer, ADR 0005 A10): every row of a loaded chunk is normalised once
    and a batch only gathers its windows, bitwise the same samples (12 golden digests on the real
    cache); about 12–13× faster inline at `W` = 100 and 1500; the per-window vectorisation A9
    planned is not built;
  - validity review of A10 2026-12-14: PASS, nothing critical; its warning (two boundary tests
    did not exercise the guards) and four suggestions are fixed (ADR 0005 E); 510 fast and 10 slow
    tests pass;
  - separation-of-concerns check 2026-12-15 (developer's request, ADR 0005 F): one row function
    for both reading paths, a two-step chunk load (rows, then windows); outputs bitwise unchanged;
  - measured 2026-12-15 by run `20261214T232441Z-b26595` (`hft bench-threads` after A10, `W` =
    1500, the developer's): the threads scale, 2 at 0.94–0.98 efficiency, 4 at 2.9–3.3×, 8 little
    or nothing more with brief memory-pressure warnings; a train epoch's data path 13 minutes
    inline, 4 on 4 threads (ADR 0005, Thread measurement after A10);
  - set 2026-12-15 (developer, decision 32): `dataset.threads` 4 and `dataset.queue_depth` 8 as
    phase 6's starting values; the phase-6 timing confirms them;
  - merged 2026-12-15 (PR #7, `ac522df`): 518 fast and 10 slow tests pass; four validity reviews
    passed (ADR 0005 C–F); D1 and D3 done, D4 and D14 continue in phase 7.
- Phase 6 stopped before the ablation, not closed (branch `refactor/phase-6-models`, not merged; plan
  approved 2026-12-15, ADR 0006):
  - timed 2026-12-15 (ad-hoc probes): the GPU is the limit, not the data path; the ablation as
    planned (65 runs, `W` = 1500, stride 5) would take months, so the window is decided by a pilot;
  - built: `hft.models` (DeepLOB, four baselines, `DataSpec`), `hft.train` (the loop, the pilot),
    `hft.eval` (point metrics, asymmetric utility, selective prediction, directional clusters, paired
    comparison), `hft pilot-window` and `hft pilot-report`; `row_step`, `history_rows`, unlabelled
    evaluation points and point states in `WindowDataset`;
  - rehearsed on real data (run `20261215T151339Z-707224`): 2.77 hours projected for the pilot;
  - pilot run 2026-12-15 (`20261215T155114Z-d45fdc`, ADR 0006 E): 5 minutes against 20 s at 3 s
    against 200 ms is inconclusive; a longer lookback and a finer resolution both lower the log-loss,
    but only by telling when the price moves, not where; no variant gave a signal or passed the gate;
  - built 2026-12-15: the horizon pilot `hft pilot-horizon` (ADR 0007, decisions 35 and 36), with four
    simple signals, a logistic regression and clusters on a relative scale; rehearsed (run
    `20261215T200856Z-afedb6`), about 1 h 45 min;
  - horizon pilot run 2026-12-15 (`20261215T211821Z-08b7c2`, 1 h 41 min, ADR 0007 E): DeepLOB is not
    shown to order the direction better than every simple signal at any horizon, and the logistic
    regression is better from 2 minutes on; it tells better whether the price moves; nothing comes near
    the 20 bps fee;
  - found 2026-12-16: the report ranks by the log-odds and ignores P(FLAT) (D21, open);
  - designed 2026-12-16, not approved and not run: a 10-second experiment and a 5/10-minute pilot
    (ADR 0007 F);
  - next: the new direction (table above, ADR 0009).
- Earlier steps:
  - Decisions 7 (phase-3 values), 8 and 13 were taken on 2026-12-06.
  - Proposals 14–20 were recorded on 2026-12-07 (§6).
  - On 2026-12-07 the developer replaced proposals 16 and 17 with requirements: three price
    representations, two volume representations, per-message OFI with the full Cont–Kukanov–Stoikov
    definition, an auxiliary input that bypasses the convolutions, and a controlled ablation
    framework.
  - `adr/0002-feature-representation-and-ablation.md` records what is decided, what is required and
    what still needs approval (decisions 21–25).
  - Conflicts with the earlier text are listed in §8.
  - The end-to-end description of the target pipeline is `modelling-logic.md`.

**Inputs.**
- `discovery-report.md`: verified findings H1–H13 and N1–N20, at commit `490027e`.
- The long-term requirements: `local-pipeline-requirements.md`, `data-contract.md`,
  `evaluation-protocol.md` and `data-download.md`.
- The existing refactoring docs: `refactor-plan.md`, `file-map.md` and `known-defects.md`.
- The framework rules in `.claude/rules/`.

**Relation to `refactor-plan.md`.**
- Approved 2026-12-05 (decision 1); this plan replaces that file's phase table.
- Its rules 1–8 stay in force: in-place `git mv`, do not reproduce old metrics, one phase per branch,
  tests first, literals move to config unchanged, delete dead code, scope discipline, and the user
  runs anything long or credentialed.
- The phase order and scope change for the reasons given in §2.

---

## 1. Assessment of the discovery findings

Each finding falls into one of three groups:

- **Fix.** The defect would carry into the target design unless something deliberately prevents it.
  It needs a design constraint and a test.
- **Obsolete.** The code that causes it is deleted or replaced by the target architecture. It still
  needs a guard test, so the defect cannot come back in the new code.
- **Irrelevant.** It concerns old artifacts or documentation that the target does not use. No work
  beyond recording it.

### 1.1 Fix: these become requirements and tests

| Finding | Why it is not just "obsolete" | Design answer | Phase |
|---|---|---|---|
| **N1 / H8**: predictions shuffled and offset by a window | Any new eval that collects predictions from a loader can repeat it. It is the single most damaging defect. | A `Predictions` record that carries its own decision timestamp, taken from the dataset, never from position. Eval iterates sequentially. Joins with prices go by timestamp only. | 7 |
| **H1 / N3**: self-tail normalisation | The idea of pooled statistics survives in the target, so the order of operations must be made explicit. | Statistics for day D come only from days D−k…D−1. Warm-up days produce no features. | 3 |
| **H2 / N2**: labels from z-scores | Normalised and raw arrays live side by side in the cache. | Labels are a separate stage whose only input is raw Float64 mid. The function signature does not accept features. | 4 |
| **H5**: threshold only ever applied to z-scores | The value has to be chosen anew. | A threshold-evidence report on train days only. The user sets the value. This is a gate before any result-producing training. | 4 |
| **H3**: row-counted windows across gaps | Irregular sampling is a property of the data. | Gap mask per day; horizon as a duration; invalid windows excluded. | 2, 5 |
| **H4**: fractional split, val reported as test | The splitting logic is new code. | Date-based splits plus embargo from config, validated before any work starts; a guard on the test split. | 5 |
| **H6 / N15**: frictionless backtest, wrong metric definitions | The backtest is rewritten, but the streak strategy is ported. | Fees, latency, buys at the ask and sells at the bid; no sessions; daily net Sharpe on calendar days; gross and net both reported. | 8 |
| **N6**: float16 storage | Fixing H2 inside a float16 path turns every 2025 price into `inf`. | Features float32, mid float64. A grep test forbids `float16` in `src/`. | 3, 4 |
| **N9**: eval parameters not tied to the model | A model can be scored with labels it was not trained on. | The checkpoint carries its `DataSpec` and the training run's effective config. Eval refuses a mismatch. | 6, 7 |
| **N11**: swallowed failures, global `filterwarnings` | Easy to reintroduce. | The runner marks the stage failed and writes no output. A check forbids bare `except: pass` and global warning filters in `src/`. | 1 and every later phase |
| **N13**: feature column layout | The DeepLOB convolutions assume a particular layout. | Choose the layout explicitly (decision 8) and assert it in a test. | 3, 6 |
| **N17**: unversioned input | Required by reproducibility rule T1 in `local-pipeline-requirements.md` (traceable code, config, data and seed). | A raw manifest with sha256 per day; run records reference input days by hash. | 1, 2 |
| **H11 (seeds, config, tests)** | — | `set_seed` driven by config, pydantic config, tests for every stage. | 1 |
| **N16**: notebook outputs not from the code shown | Process rule. | Notebooks are committed without outputs, and the fast check enforces it. | 0 |

### 1.2 Obsolete after refactoring, with a guard test

| Finding | Removed by | Guard |
|---|---|---|
| H7: overlapping files, epoch-zero `origin_time` | Superseded: the Binance/lakeapi source is gone. The Bybit ingest has one file per day, `ts` as the only clock and sequence checks | Reconstruction tests; per-day manifest |
| H9: CUDA at import, cuDF/CuPy, AMP | `hft.device`, polars, plain float32 | Import of all modules prints nothing on CPU; grep test for `cuda`, `cudf`, `cupy`, `autocast`, `GradScaler`, `float16` |
| H10: duplicate trainer, `obsolete/`, nested directory, paths | Duplicate and nested directory removed in phase 0; `obsolete/` kept as `legacy/` (decision 2); paths from config | No repo name, `data_normalized` or `data_raw` literal in `src/` |
| H12: artifacts in git, every tick plotted | Untracked in phase 0; downsampling in phase 9 | No tracked file over 1 MB; point limit per trace |
| N7: stale classification report | New trainer writes per-epoch metrics from that epoch | Test: improvement at epoch 3 records epoch 3's metrics |
| N8: gradient accumulation and loss bookkeeping | Micro-batches and accumulation dropped (decision 10) | Logged train loss is on the cross-entropy scale (test against a fixed batch) |
| N10: raw-price lookup by clipped dates | Raw store by UTC day; as-of join | Backtest on a request inside a day returns real prices or raises |
| N12: training ignores the date range inside files | Splits by day from config | All dataset timestamps lie inside the configured split |
| N14: visualisation scripts do not match pipeline outputs | Viz reads the run's artifacts | Smoke run from predictions to figure |
| N18: `input()` in pipeline code | CLI only | Grep check |
| N20: minor code smells | Rewrite | — |

### 1.3 Irrelevant to the target: record only

| Finding | Why it needs no work |
|---|---|
| N4: epoch-1 checkpoint | The old model is not carried forward (refactor rule 2). Its lesson, recording every epoch, is covered by N7's guard. |
| N5: training code not runnable from HEAD | The old metrics are not reproduced. Only relevant if the user wants a forensic check (decision 4). |
| N19: misleading notebook "accuracy" | The notebook is replaced. `evaluation-protocol.md` defines the metrics. |
| H11 / H13: README mismatches (`split_batches`, ratios, WSL/RAPIDS) | The README is replaced. Where code and README disagree, the code's value moves to config (rule 5). |
| H6: "next-day close" | The block was unreachable, and the backtest is rewritten anyway. |

### 1.4 Corrections the documentation needs (phase 0)

`discovery-report.md` §6 lists statements in `docs/project/` that the code contradicts:

- **D6:** the "next-day close" description is wrong.
- **D8:** the "all modules fail" claim is too strong.
- **D9 and `file-map.md:14`:** the description of the duplicate trainer is backwards.
- **D4:** a separate March evaluation exists.
- **D13:** misses the shuffle.
- **`data-contract.md:33`:** mixes figures from two samples.
- **`file-map.md:8`:** wrong description of the ingest notebook.

These are fixed first, so later phases do not build on wrong descriptions. New entries are added to
`known-defects.md`:

| New ID | From | Title |
|---|---|---|
| D14 | N1 | Predictions are permuted in time and stamped one window early |
| D15 | N6 | float16 storage makes raw prices infinite |
| D16 | N9 | Evaluation parameters are not bound to the trained model |
| D17 | N11 | Failures are swallowed and output looks complete |
| D18 | N13 | Feature column layout is implicit |

---

## 2. Assessment of the requirements in `docs/project/`

The requirements are sound. Every one of them answers a defect that actually occurred. The changes
below remove complexity that no current requirement needs, and close gaps between the docs and the
framework.

### 2.1 Keep unchanged

- Causal per-day normalisation.
- Raw-mid labels with a time horizon.
- Gap mask.
- Date splits with embargo and test guard.
- Baselines and per-day metrics.
- Cost-aware backtest.
- Daily, atomic, resumable ingest with a manifest.
- Run directory with a manifest.
- Content-keyed stage caches.
- Polars instead of pandas/cuDF.
- Plain float32 on MPS or CPU.

### 2.2 Simplify

| Current docs | Proposal | Reason |
|---|---|---|
| `features/<hash>/…/{X, ts, mid, y}`: labels inside the feature cache | Two caches: `features/<hash>/` (X, ts, mid) and `labels/<hash>/` (y) | Requirement R2: changing the threshold must not rebuild normalisation. It also makes "labels never see features" structural (D2). |
| Windows may cross midnight when the data is continuous (`data-contract.md`, "Gaps") | Windows and horizons stay inside one UTC day (decision 6) | The loss is (window + horizon) / 1 day of samples: about 0.7 % for 20 s + 10 min and about 1 % for 5 min + 10 min (the chosen horizon, ADR 0003 A6). Bybit day files are not continuous at midnight anyway: a hole of up to 3 s, and `segment` restarts. In exchange, the dataset becomes a per-day index with no cross-file stitching, which is the source of H3/H7-type bugs. |
| `run.log` + `events.jsonl` + `manifest.json` + `metrics.json` | `run.log`, `manifest.json`, `metrics.json` | `events.jsonl` serves no listed requirement. The manifest already holds per-stage status (O4). |
| MLflow as the comparison index (R5, phase 7) | `hft runs list / show / diff` over the JSON files. MLflow deferred (decision 5). | The `run-record` skill: MLflow "is never a mandatory dependency". With one user, diffing JSON covers R5 until the number of runs makes it a bottleneck. |
| Trainer keeps AdamW, early stopping and checkpointing, drops AMP | Also drop micro-batches and gradient accumulation | They existed for a 4 GB GPU. On unified memory a plain batch is simpler, and N8 disappears. Re-add only when a measured memory limit requires it. |

### 2.3 Defer, each with a condition to reopen it

| Deferred | Reopen when |
|---|---|
| `hft replay` (batch/online parity, old phase 10) | A live feed is decided on (`local-pipeline-requirements.md` §7 already rules out live trading for now) |
| `bars()` and `trades` ingestion | A model needs traded volume (existing DECISION in `data-contract.md`). **Reopened by decision 39:** Bybit's archive has every trade of the perpetual (ADR 0009 B) |
| Walk-forward mode | A single chronological split gives results worth stress-testing |
| `hft runs gc`, run lock, OS notification | Disk fills, two heavy jobs collide, or a training run exceeds about an hour. Each is small; none is needed on day one. |
| MLflow | Comparing more than about 20 runs by `runs diff` becomes slow |

### 2.4 Gaps between the docs and the framework (closed in phases 0 and 1)

- **No root `CLAUDE.md`.** The framework requires one: tools with reasons, commands, data root,
  the fast-check command (`.claude/rules/framework.md`).
- **The docs cite skills that do not exist:** `/lob-download`, `/data-contract`, `/eval-protocol`,
  `/viz`, `/add-model`. Replace them with links to the actual files (`data-download.md`,
  `data-contract.md`, `evaluation-protocol.md`) or to the existing framework skills.
- **The hooks are inert.** `scripts/check` and `scripts/format` do not exist, and
  `DS_IMMUTABLE_PATHS` is unset. Requirement D5 (fast feedback) is not yet met.
- **`docs/test-log.md`**, which `evaluation-protocol.md` uses for final test runs, does not exist.
  Still open: it is created in phase 7 together with `eval --final`, its only writer.

---

## 3. Target architecture

```
src/hft/
  config.py        pydantic models for every config section; load + validate + resolve
  device.py        get_device(cfg) -> torch.device; no side effects at import
  seed.py          set_seed(seed)
  runner/          stage registry (ordered list), cache keys, atomic output, run dir, manifest, logging
  runs.py          list / show / diff over run directories
  data/
    bybit.py       archive URL and file names
    book.py        exact-key order book
    reconstruct.py replay of a day's messages -> top-N rows, validity, checks
    convert.py     raw file -> day Parquet (streaming); verify.py, schema.py
    store.py       store layout, per-day manifest
    cleanup.py     safe raw-file deletion
    ingest.py      download, per-day loop, report (hft ingest)
    gaps.py        per-day breaks and block ids (gap, segment, valid)
  features/
    grid.py        as-of resampling to the 200 ms grid; edge rule (decision 22)
    events.py      per-message OFI (Cont–Kukanov–Stoikov); interval aggregates
    represent.py   price (raw | ticks | bps) and volume (raw | log1p) representations; auxiliary
                   columns (mid return, OBI); one pure function shared by stats and dataset
    normalize.py   per-day sufficient statistics per representation; causal z-score; cache writer
  labels/
    forward.py     raw-mid forward return over a duration -> {DOWN, FLAT, UP, invalid}
    evidence.py    |r| distribution, class balance per candidate threshold, spread (train only)
  datasets/
    splits.py      Split enum, date ranges, embargo validation, test guard
    windows.py     WindowDataset over memmapped day caches; valid-index construction (the
                   sampler); the representation and z-score of a row (decision 23), once per row
                   of a preloaded training chunk (decision 29 as amended, ADR 0005 A10) or per
                   window from the memmaps; batches gather the windows
    npy.py         .npy read into RAM past the page cache (F_NOCACHE)
    producer.py    batches prepared on a thread pool over a loaded chunk, in order (decision 32)
    bench.py       hft bench-data: data-path throughput as a tracked run (decision 30)
    chunk_bench.py hft bench-chunks: chunked shuffle by memmap, preload or prefetch (decision 31)
    thread_bench.py hft bench-threads: batch preparation on 1, 2, 4, 8 threads (decision 32)
    probes.py      macOS memory, paging, disk and page-cache probes for the measurements
  sections/        one pydantic model per config section (decision 28); hft.config aggregates
  models/
    base.py        Forecaster protocol + DataSpec
    baselines.py   majority, stratified, persistence, imbalance_l1
    deeplob.py     DeepLOB (float32, device-agnostic); optional auxiliary input before the LSTM
  train/           training loop, early stopping, checkpoint + resume, per-epoch metrics
  eval/
    predictions.py Predictions(ts, y_true, y_pred, proba): ordered, timestamped
    metrics.py     metric set per split and per day; baselines in the same table
  backtest/        fills (ask/bid, latency, fees), streak strategy, P&L and metrics
  viz/             downsampled figures and HTML report from run artifacts
  cli.py           hft run [--from/--to/--force] | runs | ingest; later eval --final, report
configs/           smoke.yaml (synthetic), bybit-spot-btcusdt.yaml (real data); values from the user
tests/             flat, one file per module or invariant (test_causality.py, test_hygiene.py, …);
                   helpers.py, book_factory.py, lob_factory.py; scripts/smoke runs configs/smoke.yaml
scripts/check      ruff + pytest -m "not slow"   (the hook target)
scripts/format     ruff format <file>
```

**Contracts that make the critical defects structurally impossible.** These matter more than any
individual fix.

1. `hft.labels.forward.labels(mid2: int64[], block: int32[], steps, threshold_bps)` takes twice the
   mid in half-ticks and refuses float input (ADR 0003 C7), never a feature array, so H2 is
   ruled out by the signature.
2. `features.normalize.stats_for(day)` reads only cached statistics of earlier days, so H1 is ruled
   out by construction and checked by the perturbation test.
3. `WindowDataset.read(day, row)` returns a `Batch` with the level block, the auxiliary block, `y`
   and `ts` (the decision time) per sample (ADR 0005 B3), and `Predictions` requires `ts`. There is
   no positional alignment anywhere, so N1 and H8 are ruled out.
4. `hft.datasets.splits.days(cfg, Split.TEST)` raises unless `allow_test=True` (the phase-5
   `WindowDataset` adds the same guard), and only `eval --final` passes it.
   This rules out H4 test leakage.
5. The backtest takes `Predictions` plus the raw store and fills strictly after `ts + latency`,
   which rules out H6's same-row fills.

**Stages in `hft run`** (a fixed order; no DAG):

```
features → feature_report → label_report → labels → train → eval → backtest → report
```

- `ingest` is separate (`hft ingest`). The user runs it because it takes hours, and its output is
  the immutable input, not a run artifact. Each ingest execution still writes its own run record.
- Splits and windows are not stages. The index is cheap to compute from config and the caches.

**Run directory:** `$HFT_DATA_ROOT/runs/<run_id>/{manifest.json, config.yaml, run.log, metrics.json,
artifacts/}`. The manifest records:

- git sha and dirty flag
- resolved config
- input day hashes
- per-stage status, duration and cache hit or miss
- seed
- environment (`uv.lock` hash, torch version, device)
- `provisional` flag and reasons: dirty tree, smoke config, frictionless backtest
- reproducibility gaps

**Cache key** = hash(declared config section, upstream keys or input hashes, source of the stage's
package). Logic changes invalidate the cache mechanically, not by a hand-bumped version.

---

## 4. Phases

Every phase ends with the definition of done in §4.12. Phases 0–4 produce no model result on
purpose.

### Phase 0: Ground truth and repository hygiene
**Goal.** Make the repository honest and the documentation consistent before any code moves.
**Depends on.** Approval of this plan; decisions 1–3.

| Item | Action |
|---|---|
| `known-defects.md`, `file-map.md`, `data-contract.md` | Apply the corrections in §1.4; add D14–D18; replace references to non-existent skills (§2.4) |
| `refactor-plan.md` | Replace the phase table with a pointer to this plan; keep the rules |
| `README.MD` | Replace with a short README: what the project is, that the reported metrics are invalid and why (one paragraph, linking `discovery-report.md`), and that setup follows in phase 1 (decision 3) |
| `CLAUDE.md` (new) | Purpose, data root, stage list, docs pointers, tool choices with reasons (uv, polars, pydantic, torch, ruff, pytest), fast-check command |
| `single_model_parallelism.py` | `git rm` |
| `obsolete/` | `git mv obsolete legacy`; reference code, never imported (decision 2) |
| `results/`, `models/`, nested `szakdolgozat-high-freq-btc-prediction/` | `git rm -r --cached`; local copies moved into `legacy/` and ignored (decision 2) |
| `.gitignore` | Add `data/`, `models/`, `results/`, `runs/`, `*.parquet`, `*.pt`, `.venv/`, the ignored `legacy/` subfolders, `.claude/settings.local.json` |
| `.claude/`, `docs/project/` | Commit them; they were never tracked |
| Tracked notebooks | Strip outputs. Record the Google Drive sample links from `validation_and_strategy.ipynb` in `docs/project/data-download.md` first, as a note, not fetched. |

**Risks.** The README change is visible to anyone reading the thesis repo, so the user approves the
wording. Removing tracked artifacts does not shrink history (66 MB stays in `.git`). Rewriting history
is out of scope unless the user asks.
**Acceptance.**
- `git ls-files` has no file over 1 MB.
- No tracked notebook contains outputs.
- `known-defects.md` status table lists D1–D18 (D19 added 2026-12-08).
- No document references a skill that does not exist.

### Phase 1: Scaffold and pipeline skeleton
**Goal.** An installable package with config, device, seeding, stage runner, run records and the
fast check, proven end to end on synthetic data. This serves requirements R1, R7, R8, T1, T3, D1–D3,
D5, D7 and O4–O8.
**Depends on.** Phase 0.

| Item | Action |
|---|---|
| `pyproject.toml`, `uv.lock` | Python version (decision 7), torch, polars, pydantic, pyyaml, plotly; dev: ruff, pytest. `requirements.txt` removed. |
| `hft/config.py` | Top-level `Config` with sections `data`, `features`, `labels`, `splits`, `model`, `train`, `eval`, `backtest`, `viz`, `run`. Unknown keys rejected. Cross-field checks (embargo ≥ window + horizon + stride) added in phase 5. |
| `hft/device.py`, `hft/seed.py` | `get_device("auto"/"cpu"/"mps")`; `set_seed` covering python, numpy and torch |
| `hft/runner/` | Stage registration, cache key, temp-dir-then-rename output, run directory, manifest (written on failure too), logging to `run.log` and terminal; `--from/--to/--force` |
| `hft/runs.py` | `hft runs list / show / diff` |
| `hft/cli.py` | `hft run --config`, `hft runs …`; one subcommand per stage added as each phase lands |
| `tests/factories.py` | Synthetic LOB day generator (configurable rate, gaps, levels, price path), reused by every later phase |
| `configs/smoke.yaml` | Synthetic data root in a temp directory; a trivial demo stage until real stages exist |
| `scripts/check`, `scripts/format` | Turn on the existing hooks |
| `tests/test_hygiene.py` | Import-without-side-effects test; forbidden-pattern grep (`cuda`, `cudf`, `cupy`, `pandas`, `float16`, `autocast`, `GradScaler`, `input(`, `filterwarnings("ignore")`, repo-name and `data_raw`/`data_normalized` literals) |

**As built.** Three deviations from the table above, all to avoid code that nothing uses yet:
- The synthetic LOB factory moves to phase 2, its first consumer.
- `src/` has no demo stage. The runner is tested with stages defined in `tests/helpers.py`, and the
  smoke pipeline stays empty until real stages exist.
- polars and plotly are added in the phases that first use them.

uv is limited to macOS arm64 (`[tool.uv] environments`), because torch ≥ 2.12 ships macOS 14+
wheels only.

**Risks.**
- Over-building the runner. Keep it to an ordered list. The runner gets no plugin system and no DAG.
- Mechanical source hashing must include the stage's whole package, or a change in a helper will not
  invalidate the cache.

**Acceptance.**
- `uv sync && ./scripts/check` is green on a clean clone.
- `uv run hft run --config configs/smoke.yaml` finishes in under a minute on CPU and writes a complete
  manifest.
- A second identical run reports a cache hit for every stage; `--force` recomputes.
- A stage that raises leaves no output directory, sets status `failed` in the manifest and exits
  non-zero; `runs/latest` does not move.
- An invalid config (an unknown key, a wrong type) fails before any stage starts.
- Same seed gives an identical manifest except for timing; a dirty tree sets `provisional`.

### Phase 2: Raw data layer (ingest, store, gaps)
**Goal.** An immutable, verified daily order book store and a gap mask. This closes the gap part of
D3 and covers N10 and N17. D7 is superseded by the source change.
**Depends on.** Phase 1.

**Source change (2026-12-05).** lakeapi (paid, Binance spot) is gone. The only source is Bybit's free
historical archive, spot BTCUSDT, one zip of JSON-lines snapshot/delta messages per UTC day for the
200-level book. Nothing produced from the Binance data is comparable with what follows.
`I_lakeapi.ipynb` and `data_quality_check.ipynb` are deleted (their content is at `490027e`); nothing
of them carried over.

| Item | As built |
|---|---|
| `hft/data/bybit.py` | URL and file names of a day |
| `hft/data/book.py` | Full book per side on exact fixed-point keys; snapshot, absolute-size deltas, top N |
| `hft/data/reconstruct.py` | Replay in file order: one row per message inside the day, validity flag, sequence violations, integrity checks, snapshot kinds |
| `hft/data/convert.py`, `verify.py`, `schema.py` | Streaming conversion to Parquet in row groups; re-open and verify; the 46-column schema (with `valid` and `segment`) |
| `hft/data/store.py` | Store layout and per-day JSON manifest |
| `hft/data/cleanup.py` | Raw-file deletion only when provably safe; dry run; report of unlisted files |
| `hft/data/ingest.py` | Download (atomic, MD5-checked, retries, bounded prefetch), the per-day loop, single components, report; every execution is a tracked run |
| `hft/runner/record.py` | Run-record helpers moved out of `runner/run.py`, shared by `hft run` and `hft ingest` |
| CLI | `hft ingest run [--cleanup-dry-run]`, `download/convert/verify --date`, `cleanup [--date] [--dry-run]`, `report` |
| `hft/data/gaps.py` | **Built in phase 3** (PR #4): block ids from gaps, `segment` and `valid` |

Documentation: `data-download.md`, `data-contract.md`, `bybit-format-notes.md` (observations on
seven sample days).

**Decisions taken 2026-12-05.** One row per applied message (no resampling at ingest); `ts` is the
clock; gap threshold 2 s; data root `~/hft-data`; raw directory `~/data/lob-raw`; stop below
100 GB free disk; period 2025-05-01 → 2026-12-04; 10 levels per side.

**Assumptions from the old Binance data that remain** (not fixed in phase 2; owned by the phase
that replaces the code):
- The root scripts and notebooks (`gpu_loaders.py`, `deeplob_optimized.py`,
  `II_preprocessing_normalize_data.py`, `IV_validation.py`, `trading_strategy.py`,
  `V_trading_strategy_visualization.py`, `model_sentiment_visualization.py`,
  `validation_and_strategy.ipynb`) read `received_time`/`origin_time`, 20 levels and the 15-day
  lakeapi file names. They are not run again; phases 3–9 replace them (`file-map.md`).
- `README/*.md` (old thesis notes) describe lakeapi and Binance. Phase 10.
- Decision 7's old values (window 100 ticks, horizon ≈ 100 ticks, stride 5) assume Binance's
  ~6.3 rows/s. Phases 3–5, after decision 13.

**Risks.**
- Deleting raw files makes the 10-level, one-row-per-message choice final; re-converting needs a new
  download (39 GB).
- The push grid changes within the period (200 ms → 100 ms) and quiet intervals produce no row, so
  tick counts are not durations (decision 13).
- Bybit's archive can change or disappear; each day's sha256 and etag are recorded.

**Acceptance.**
- Hand-written message tests: snapshot then deltas; update, insert, delete; delete of a missing
  level; mid-stream snapshot and service restart; update gap; crossed book; thin side; day already
  present locally; cleanup refuses unverified days and paths outside the raw directory. Done.
- Re-running is a no-op for verified days. Done.
- A kill mid-day leaves nothing that passes verification. Done (`.part`, `.parquet.tmp`).
- Three consecutive real days end to end with cleanup in dry-run mode. Done 2026-12-05.
- **User action:** run the full period (`data-download.md`). Done 2026-12-06: 583/583 days verified,
  22.3 GB, 0 invalid rows, 90 days with a gap warning, 29 days with more than one segment; the push grid
  switches from 200 ms to 100 ms on 2026-03-19 (ADR 0001).

### Phase 3: Causal features
**Goal.** Look-ahead-free features: a per-day grid cache and causal statistics per representation.
This closes D1, D15 and D18.
**Depends on.**
- Phase 2 (store).
- Decisions taken on 2026-12-06: 13 (200 ms grid, state as of the end of each interval), 8 (per-level
  layout) and 7 (`k` = 5, depth 10, window gap threshold 2 s).
- Requirements of 2026-12-07 (ADR 0002 B): the processing order, per-message OFI, the price and
  volume representations, and the auxiliary columns.
- Decided on 2026-12-08: 15 (zero-σ rule), 22 (edge rule), 23 (storage), the split dates, the name
  `absolute_ofi_sum`, and `update_count` counting every message (ADR 0002 A7–A12).
- Decided on 2026-12-08: 6 (windows and horizons inside one UTC day); 21 (no special regime
  handling; `update_count` and `book_age_ms` diagnostics only); the σ floor values (half the
  train-minimum rolling σ). Nothing is open for this phase.

Builds `hft/data/gaps.py` (gap, `segment` and `valid` mask) as its first item.

**Processing order** (ADR 0002 B1):
1. stored messages;
2. block ids;
3. per-message OFI inside each block;
4. 200 ms as-of grid and interval aggregates;
5. representation;
6. causal z-score.
**Moves.** `git mv II_preprocessing_normalize_data.py hft/features/normalize.py`, then rewrite.

| Item | Action |
|---|---|
| `hft/data/gaps.py` | Per row: a break before row `i+1` if `ts[i+1] − ts[i]` exceeds the gap threshold, if `segment` changes, or if a row has `valid = false`. From the breaks, a **block id** per row (a stretch with no break). On the grid, a point takes its as-of row's block, or −1 if it lies inside an over-threshold step or its as-of row is invalid. Nothing is filled. |
| `hft/features/grid.py` | As-of resampling of one day to the grid (decision 13): grid points at `midnight + n × grid_ms`, from the first `ts` to the last; the value at `g` is the book after the last row with `ts ≤ g` (the last of equal `ts`). |
| Edge rule (decision 22) | The first grid point of every block gets −1, for every feature configuration, so all experiments share one sample set |
| `hft/features/events.py` | Per-message OFI between consecutive rows of one block, with the full Cont–Kukanov–Stoikov rules for best-price moves (`data-contract.md`). Per grid interval `(g − grid, g]`: `net_ofi`, `absolute_ofi_sum`, `update_count`, `book_age_ms`. Nothing across a block boundary; an empty interval inside a block is zero activity, a point outside a block is −1 and never zero-filled. |
| `hft/features/represent.py` | One pure function shared by the statistics and the dataset: mid from the level-0 ticks; price `raw`, `ticks` or `bps`; volume `raw` or `log1p`; derived auxiliary columns `mid_return` (within a block), `obi_l1`, `obi_l10`. The tick (0.1 $, measured on all 583 days) is asserted on the data. Fixed column schema; the level layout of decision 8 is unchanged. |
| `datasets/splits.py` (minimal, pulled forward from phase 5) | Date ranges from config; `days(split, allow_test=False)`; the test guard. Needed for the train-only parts of the regime report. |
| Regime report | Two parts. **Descriptive (full period):** documents the switch, with its date, message rates and data quality, and informs no modelling choice. **Modelling evidence (train days only):** for every auxiliary column, written to the stage's artifacts: the distribution before and after 2026-03-19, both raw and after the z-score; the distribution of the single-day σ; and the distribution of the **5-day rolling σ**, the σ actually applied to each day D (from D−5 … D−1). The rolling σ is shown in total and per regime, with its minimum, low quantiles and the days that produce them. It is the evidence for decision 21, for including `book_age_ms`, and for the floor values of decision 15, since the floor is compared with the rolling σ, not with a single day's. **The σ statistics that inform the floor values are computed on train days only** (each day's rolling σ uses D−5 … D−1, which for the first train days are warm-up days); the report asserts that it read no val or test day, as the phase-4 evidence does. |
| Real-data check (`slow` test) | Opens one stored day under `run.data_root` (skipped if absent): schema, `ts` non-decreasing, `valid`, `segment` non-decreasing from 0, gap mask agrees with the manifest's gap count |
| Per-day sufficient statistics | count, mean and M2 (sum of squared deviations) over the day's usable grid points, in one pass for every representation: price `raw`/`ticks`/`bps` and size `raw`/`log1p`, each pooled per kind; every auxiliary column, derived ones included. One small file per day. Merged with the pairwise (Chan) formula, which stays exact for prices near 10⁵ where sum and sum of squares lose precision. Causal online statistics, so they run on every day (`data-separation.md`). |
| `stats_for(D)` | Merges days D−k…D−1 only; raises for warm-up days and when one of those days is missing |
| Feature writer | Decision 23: `cache/features/<key>/date=D/` with `ts` int64 ns, `block` int32, `price` int32 ticks `[n, 20]`, `size` float32 `[n, 20]`, `net_ofi` and `absolute_ofi_sum` float32, `update_count` and `book_age_ms` int32, and `meta.json`. Every grid point of the day is stored, gaps included. 46 columns, about 81 MB a day and 47 GB in all (47 columns, about 83 MB a day and about 45 GiB since `net_ofi_deep`, decision 26). Nothing is normalised. Column names and order are asserted and written to `meta.json`. |
| Stage | `features`: the grid cache and the statistics, with a cache key over the feature config and the input day identities (manifest raw sha256 and Parquet size). The representations to compute statistics for are listed in config. |

**Risks.**
- Columns with zero variance over the `k` statistic days (decision 15).
- Disk:
  - At most 432,000 grid points a day.
  - The representation-independent cache is about 81 MB a day and 47 GB for the period
    (decision 23); with `net_ofi_deep` (decision 26) about 83 MB a day and 45 GiB.
  - There are no normalised per-experiment caches; one would cost about 40 GB.
  - A size check runs before building. 187 GB were free on 2026-12-06.
- The interval aggregates may not be comparable across the push-grid switch (about 1 message per
  interval before 2026-03-19, about 2 after). Measured in the full-period report: only
  `update_count` and `book_age_ms` shift, and both became diagnostics only. The model's auxiliary
  columns need no special handling (ADR 0002 A16, A17).
- OFI and `absolute_ofi_sum` are heavy-tailed in BTC. Neither is clipped or transformed without a measurement
  and a decision.

**Acceptance.** These are the acceptance tests for D1, plus the grid and feature-set tests:
- Multiplying the prices of day 6 onward by 10 leaves the features of days ≤ 5 bit-identical.
- Changing any row after grid point `g` leaves every value at `g` unchanged. A later arrival of the
  next row can only turn `g` unusable (the gap rule looks at that arrival), never change a value of
  a usable point.
- The statistics equal a direct computation over D−k…D−1.
- A warm-up day yields nothing or raises.
- The mid computed from the cached level-0 ticks is float64 and equals the raw `(bid_0 + ask_0)/2`
  of the as-of row.
- Every grid point of a day is in the cache, gap points included, so `ts[j] = first + j × grid_ms`.
- Grid: a hand-built message sequence gives the expected as-of row per grid point, including equal
  `ts`, a message exactly at `g`, and no point before the first or after the last row.
- Gaps: an over-threshold step, a `segment` change and an invalid row each start a new block; grid
  points inside a gap get −1.
- Representations before the z-score:
  - adding a constant to every price leaves `ticks` unchanged;
  - multiplying every price by a constant leaves `bps` unchanged;
  - a hand-built book gives the expected ticks, bps, `log1p` sizes, OBI L1 and OBI L10.
- OFI, one hand-built case per row of the Cont–Kukanov–Stoikov table: bid price up, unchanged and down;
  ask price up, unchanged and down. Includes the example "bid 60,000.0 → 60,000.1, size 5 → 3 gives +3".
- Aggregates:
  - the three-message example (`net_ofi` 0, `absolute_ofi_sum` 26, count 2);
  - an empty interval inside a block gives 0, 0, 0 and a growing age;
  - no OFI is computed across a gap, a `segment` change or an invalid row;
  - the first grid point of a block is −1.
- `mid_return` is never computed across a block boundary and uses Float64 mid.
- The sample set (valid grid points) is identical for every feature configuration.
- The dataset's representation and z-score equal a direct computation on a synthetic day (both reading paths).
- Column order matches the schema and the decision-8 layout.
- No `float16` anywhere.
- The validity-reviewer agent signs off. **Done 2026-12-08** (no look-ahead; findings fixed).

**Amendment: deep OFI (decision 26, ADR 0002 A19, 2026-12-11).** Built on branch
`refactor/phase-4-labels` before the phase-4 runs; reviewed in the phase-4 validity-reviewer pass.
**Built 2026-12-12:** first on a dirty tree (run `20261212T112445Z-dbe5fb`, 143 s, cache since
deleted), then on the clean revision `0ffa3a7` by run `20261212T120755Z-0554c0`, which built the
current cache `c47f27…` (47 columns, schema version 2, about 192 bytes per point, about 45 GiB).
Every earlier column is identical to run `20261208T172304Z-d5cf15` on the checked days.

| Item | Action |
|---|---|
| `hft/features/events.py` | Per-message deep OFI: the CKS rules of `ofi` applied to levels 1–9 and summed without weights; NaN where `ofi` is NaN (first message of a block, unusable rows). One implementation for any level, so level 0 through it equals the existing `ofi`. |
| `hft/features/grid.py` | `net_ofi_deep`: interval sum per grid point with the `net_ofi` rules (NaN at unusable points, 0 for an empty interval inside a block). |
| `hft/features/stage.py` | Writes `net_ofi_deep.npy` (float32); adds `aux:net_ofi_deep` to the per-day statistics and its quantiles to the diagnostics. |
| `hft/features/represent.py` | `net_ofi_deep` in `STORED_AUX` and `MODEL_AUX`. |
| `hft/features/report.py` | Rolling σ of the new column (σ-floor evidence, A18 rule); the ADR 0002 C3 evidence (approved 2026-12-12). |
| Docs | `data-contract.md` (definition, cache schema), `feature-storage.md`, `modelling-logic.md`, `evaluation-protocol.md` (E8, C2 approved 2026-12-12), `CLAUDE.md`. |

Acceptance (tests first):
- A deep-level size change with level 0 unchanged gives the expected value; a level-0-only size
  change gives 0.
- One hand-built case per CKS row at a deep level, bid and ask.
- Re-indexing: taking out the best bid gives `−Σ_{k=1..9}` of the previous deep bid sizes.
- The per-message value equals the sum of single-level OFI over levels 1–9; the single-level
  function at level 0 equals `ofi`.
- No value across a gap, a `segment` change or an invalid row; NaN at a block's first point; 0 for
  an empty interval inside a block.
- Schema, statistics and `MODEL_AUX` include the column; the sample set is unchanged.
- Run: the `features` stage rebuilds the full period (about 2 minutes) with `feature_report`; the
  developer then sets the σ floor of `net_ofi_deep` (decision 15, A18 rule). The old cache
  directories are deleted only after asking.

### Phase 4: Labels and threshold evidence
**Goal.** Correct labels from raw prices, and the evidence for the user to set the threshold. This
closes D2 and D5.
**Depends on.** Phase 3 (mid and ts in the cache), the phase-5 split definition for "train days only"
(see the note below), and decision 18 (horizon candidates); the horizon and the threshold are set
at the gate.

**Note on ordering.** The evidence must come from train days only, so the split date ranges and the
`Split` enum from phase 5 are needed here. `datasets/splits.py` (date ranges plus the test guard only,
no windows) is pulled forward into phase 3, whose σ-floor evidence already needs it (decision 15);
this phase reuses it.

| Item | Action |
|---|---|
| `hft/labels/forward.py` | **Built 2026-12-12.** On the grid: the future mid is the raw mid at grid point `t + horizon`. Invalid (−1) if that point is past the end of the day or not in `t`'s block (gap, `segment` boundary, `valid = false`). Classes by threshold. |
| `hft/labels/evidence.py` | On train days, for every candidate horizon (decision 18): distribution of \|r\|, share of exact zeros, class balance for candidate thresholds, median spread in return units, and the share of \|r\| above each configured cost level (for example one and two fees per side, decision 11). Shown in total and per publication regime (before / after 2026-03-19). Written as JSON plus a small table in the stage's artifacts. |
| Stages | `label_report` (evidence, train days only) and `labels` (`cache/labels/<key>/`, separate from features; ADR 0003 C4) |
| `datasets/splits.py` (minimal) | Built in phase 3; reused here for the train-only evidence |

**Gate.** **Passed 2026-12-12 (ADR 0003 A6): horizon 600 s, threshold 20 bps; the `labels` stage
joined the pipeline.**
- The user reviews the evidence and sets `labels.threshold` and `labels.horizon`.
- No result-producing training starts before this.
- The old α = 0.002 moves to config unchanged (rule 5), with a comment that it was only ever applied
  to z-scores.

**Risks.**
- If any reasonable threshold makes FLAT dominant, the task framing (three-class, this horizon) may
  need to change. That is a research decision, surfaced here and not made in code.
- Short horizons move less than the fee. On sample days (2026-12-06) the median |r| was 0.5–2.1 bps
  at 10 s and 1.9–5.6 bps at 60 s, against fees of the order of 10 bps per side. A horizon can give
  good classification metrics and still no tradable edge; the evidence shows both so the choice is
  made knowingly (decision 18). Resolved at the gate: 10 minutes with the threshold at the 20 bps
  round-trip fee (ADR 0003 A5, A6).
**Acceptance.** These are the acceptance tests for D2:
- Labels are identical for two feature caches with different normalisation.
- A hand-built path gives the right class just above and just below the threshold.
- Perturbing prices after `t + horizon` does not change label `t`.
- A horizon past the end of the day or across a gap gives −1.
- The evidence run asserts that it read no val or test day.
- The validity-reviewer agent signs off.

### Phase 5: Windowed datasets, splits and embargo
**Goal.** The only way models see data. This closes D3 (window part) and D4, and covers N12.
**Depends on.** Phases 3 and 4.
**Moves.** `git mv gpu_loaders.py hft/datasets/windows.py`, then rewrite.

| Item | Action |
|---|---|
| `WindowDataset` | Index of valid end positions `j` per day: the whole window `j−W+1 … j` is in one block (≥ 0); `y[j] ≠ −1`; stride on the index. `__getitem__` returns `(X[j−W+1:j+1], y[j], ts[j])` from memmap; never copies the whole array; never moves it to the device whole. |
| Embargo | Config validation rejects an embargo shorter than window + horizon + stride in time. Samples whose window or horizon touches the embargo are excluded. |
| Test guard | `windows(Split.TEST)` raises without `allow_test` |
| Train sampling | Shuffle inside train only, seeded; val and test sequential. With decision 19: train uses `stride` with a new random offset `0 … stride−1` per epoch, drawn from the run seed and the epoch number, so every valid point serves as a decision point over the epochs. With decision 29 as amended (ADR 0005 A8): a seeded permutation of the train days in chunks of 64 days, each preloaded into RAM and shuffled within the chunk. |
| Batch preparation threads (decision 32, ADR 0005 A9) | A producer that prepares whole batches on 1, 2, 4 or 8 threads sharing the preloaded chunk, delivering them in order; a benchmark of the thread counts (throughput, latency p50/p95/p99, queue starvation, CPU time, speed-up, footprint). If the threads scale poorly, `read()` is vectorised over the chunk first, with byte-identical output (done in another form: A10, every row of a chunk normalised once at load). No free-threaded Python, no MPS preprocessing. |
| Evaluation sampling | With decision 19: val, test and the backtest use every valid grid point (`stride = 1`), as a live system deciding every 200 ms would |
| Representation on read | Decision 23: each sample reads its window plus one previous row from the memmap; the configured price and volume representation, the selected derived auxiliary columns and the day's z-score are applied per batch; the auxiliary block is returned separately. Throughput is measured before any optimisation. **As built (ADR 0005 A10):** one row function for both paths; a loaded training chunk is normalised once per row and batches gather their windows. |
| Window length (decision 20, ADR 0002 A20) | `W` is a config value; the index requires the whole window `j−W+1 … j` inside one block and one UTC day. `W` = 100 and 1500 must both work; the ablation's value is `W` = 1500 (developer, 2026-12-14). |
| σ floors (decision 15, ADR 0002 A18, A19) | The decided values go into config as numbers per auxiliary column: `mid_return` 5.6·10⁻⁶, `obi_l1` 0.250, `obi_l10` 0.176, `net_ofi` 0.088 BTC, `absolute_ofi_sum` 0.078 BTC, `net_ofi_deep` 0.179 BTC. The level block has no floor (σ = 0 fails). A day on which a floor binds is recorded in the run record. |

**As built (ADR 0005).**
- `hft.datasets.windows.WindowDataset(cfg, split, feature_dir=…, label_dir=…)`: `eval_points()`
  (every valid point, time order), `train_points(epoch, shuffle=True)` (stride with the per-cycle
  offset permutation by grid position, decision 19 as clarified in ADR 0005 A2), `read(day, row)`
  → `Batch(level, aux, y, ts, day)`, `floor_bound` (days on which a floor binds, for the phase-7
  run record). Plain numpy; no torch `DataLoader`.
- Config: `dataset` (window, train_stride, train_chunk_days, threads, queue_depth, price, volume,
  aux, sigma_floor) and `bench_data`, `bench_chunks`, `bench_threads` (decisions 29–32); the embargo check `embargo_days × 1 day ≥ (W + stride) × grid + horizon`.
- Each config section's model is a module of `hft.sections`; a stage's key covers the modules of the
  sections it declares instead of `hft.config` (decision 28). The keys of all four stages change once.
- `hft bench-data`: the throughput measurement as a tracked run, each setting in a fresh process.
- The guard test parses `src/` for `allow_test`; its allow-list is empty until phase 7.
- Training order (decision 29 as amended, ADR 0005 A8): `train_chunks(epoch)` splits a seeded
  permutation of the train days into ceil(n / `train_chunk_days`) even chunks, each holding the
  epoch's points of its days, shuffled; `load_chunk(days)` reads them into RAM (`npy.read_npy`)
  and normalises every row once (ADR 0005 A10, on the producer's threads); `read(day_idx, rows,
  data=chunk)` gathers the windows from there, bitwise equal to the memmap path, and refuses a day
  outside the chunk.
- `hft.datasets.producer.produce` (decision 32, ADR 0005 A9): the batches of an epoch's chunks on
  a `ThreadPoolExecutor` (or inline with 0 threads), at most `queue_depth` in flight, in order;
  per-batch read time, consumer wait and starvation. `hft bench-threads` measures it.

**Risks.** Random access across many memmapped days is slow on first touch: measured, a global
shuffle is disk-bound (ADR 0005 Measured); training reads chunks of 64 preloaded days (A8). Whether
batch preparation scales on threads is measured before the model needs it (A9); it scaled poorly at
`W` = 100, and the rows of a chunk are now normalised once (A10); after it 4 threads give about 3×
(run `20261214T232441Z-b26595`). At `W` = 1500 a training epoch is about 38.5 million samples and
a val pass 25.3 million (all val points, decision 19; 38.7 and 25.5 million at `W` = 100); the per-epoch val pass of early
stopping is a phase-7 cost to plan from the measurement.
**Acceptance.** These are the acceptance tests for D3 and D4:
- No window covers a synthetic 30 s hole.
- Every window has strictly increasing timestamps.
- Dataset length equals an independent count from the mask.
- With per-epoch offsets, the union of `stride` consecutive epochs' indices equals the full valid
  index, and the same seed gives the same offsets.
- No train timestamp (window or horizon) falls in or after the embargo.
- A test asserts that `allow_test=True` appears only in the `eval --final` path.
- Per-batch output equals a direct computation on a synthetic day, for every representation and
  auxiliary column; rows after the decision point and later days never change a sample.
- The data-path throughput is measured (`hft bench-data`) and recorded in ADR 0005.
- The chunked epoch uses every training point of the epoch exactly once (decision 19 still holds
  per cycle of `stride` epochs), and the same seed gives the same order.
- Batches are byte-identical for 1, 2, 4 and 8 threads, in the same order (decision 32).
- A batch read from a loaded chunk equals the memmap batch bit for bit, for every representation,
  auxiliary set and `W` = 100 and 1500 (ADR 0005 A10).
- The thread benchmark is measured and recorded in ADR 0005.
- The validity-reviewer agent signs off.

### Phase 6: Models and baselines
**Goal.** A replaceable `Forecaster` interface, the four baselines and a device-agnostic DeepLOB.
This closes D8 and the model part of D10.
**Depends on.** Phase 1. It can run **in parallel with phases 2–5**, because it only needs tensor
shapes and the `DataSpec` declaration; use synthetic tensors.
**Moves.** `git mv deeplob_optimized.py hft/models/deeplob.py`. File discovery is deleted, along with
the import-time prints and `time` calls.

| Item | Action |
|---|---|
| `models/base.py` | `Forecast` (class, log-probabilities, logits, times), `DataSpec`. **As built:** the baselines have `fit` and `predict(state)`, DeepLOB a `DeepLOBForecaster.predict(dataset, points)`; DeepLOB is fitted by `hft.train`, not by the predictor. |
| `models/baselines.py` | majority, stratified (seeded), persistence, imbalance_l1 (cut-offs tuned on val), per `evaluation-protocol.md` |
| `models/deeplob.py` | The paper's architecture per decisions 25 and 25a (ADR 0002 A15): three blocks of a spatial convolution (1×2 stride 1×2, 1×2 stride 1×2, 1×10) and two 4×1 temporal convolutions, 16 filters, length-preserving zero padding, Leaky ReLU 0.01; the three-branch Inception@32; LSTM 64; 3 classes. The code's Inception ratios are dropped (exception to rule 5, decided). LSTM dropout per decision 9; float32. |
| Check against the paper | **Done 2026-12-08** (ADR 0002 A15): the paper has two 4×1@16 convolutions after each of the three spatial convolutions, 16 filters, and a three-branch Inception@32; the code at `490027e` has no temporal convolution, 32 filters and a four-branch 32-channel Inception. Recorded as D19 in `known-defects.md`. |
| Window timing (decision 20, ADR 0002 A20) | Before E0: one training epoch (or a fixed number of batches) timed at `W` = 1500 (decided 2026-12-14; whether `W` = 100 is timed too is settled in the phase-6 plan); the time per full run is extrapolated and reported with the ablation's run count. A test asserts that the network accepts any `W` and keeps the time length (the aux block meets row `j`). With asynchronous batch preparation (decision 32, ADR 0005 A9): a bounded queue filled by the phase-5 producer threads while the main thread runs the model step, measured with and without overlap; recorded next to end-to-end throughput: batch latency p95/p99, queue starvation (chunk switches reported separately) and GPU idle time (the measuring method on asynchronous MPS is fixed in the phase-6 plan). The developer sets the thread count and queue depth from it. |
| Auxiliary input (ADR 0002 B7) | The auxiliary block (`W × K`) bypasses the convolution and Inception stack and is concatenated with its output per time step, before the LSTM. The stack must keep the time length `W`; a test asserts it and that aux row `j` meets level row `j`. With `K = 0` the module equals the original; with `K > 0` only the LSTM input width changes (`4 × hidden × K` more weights, logged). One configured class, no per-experiment copies. `DataSpec` names both blocks. |
| Reference architecture (decisions 25, 25a) | Decided 2026-12-08: the paper's version. Fixed before E0 and through E0–E8. Tests: a forward pass keeps the time length `W` at every stage (`W` = 100 and 1500); the parameter count matches the layer list in ADR 0002 A15. |
| Multi-scale input | **Dropped 2026-12-12** (decision 20, ADR 0002 A20): no coarse second branch and no coarser grid; the only longer context is a longer window on the 200 ms grid. |

**Risks.**
- MPS support and speed for LSTM and Conv2d at this size are untested. CPU fallback through
  `get_device`.
- The input layout change (decision 8) means the old checkpoints cannot be loaded. That is accepted;
  they are not used.

**Acceptance.** These are the acceptance tests for D8:
- Importing every `hft` module prints nothing.
- The forbidden-pattern grep test passes.
- A forward pass on CPU, with the batch shape from the smoke config, returns `[batch, 3]`, with and
  without the auxiliary block.
- With `K = 0` the parameter count equals the original's; with `K > 0` it grows by exactly
  `4 × hidden × K`.
- Changing aux row `j` changes the LSTM input at step `j` only (alignment).
- Each baseline passes a hand-checkable case.
- A model saved and loaded round-trips with its `DataSpec`.

### Phase 7: Training and evaluation
**Goal.** Reproducible training with model selection on val, and an evaluation that reports the
protocol's metric set with baselines and correctly timestamped predictions. This closes D10 (seeds),
D13, D14 and D16.
**Depends on.** Phases 5 and 6.
**Moves.** `git mv III_single_model_parallelism.py hft/train/loop.py` and
`git mv IV_validation.py hft/eval/run.py`, then rewrite.

Training and evaluation are one phase because early stopping needs the val metrics. Writing the
metrics twice is what produced the duplicated sklearn and GPU code in the old repo.

| Item | Action |
|---|---|
| `train/` | AdamW (`lr`, `weight_decay` from config: old values 1e-3 and 1e-4 unchanged); plain float32 batches (decision 10); early stopping on the val metric from config; per-epoch train/val metrics to `metrics.json`; checkpoint every epoch plus the best; `--resume`; asynchronous batch preparation with the phase-5 producer (decision 32), thread count and queue depth from config, per-epoch queue starvation and GPU idle time in the run record; batches byte-identical for any thread count |
| `eval/predictions.py` | `Predictions` with `ts` (decision time = timestamp of the window's last row), `y_true`, `y_pred`, `proba`; saved as Parquet, sorted by `ts` |
| `eval/metrics.py` | Class distribution, confusion matrix, per-class P/R/F1, macro F1, directional F1, MCC, log-loss; per day, then mean ± std across days; baselines in the same table |
| Calibration (decision 27, ADR 0002 A21) | Per evaluated split and class: reliability table (bins fixed when phase 7 is planned) and expected calibration error, in total and per regime; in `metrics.json` and the report. Tests: perfectly calibrated synthetic probabilities give an error near 0; constant over-confident ones give the known gap. Not a selection metric. |
| `eval --final` | The only `allow_test=True` call; appends to `docs/test-log.md`, which this phase creates (header only) |
| Config binding | Eval loads the training run's `DataSpec` and label config; a mismatch raises |
| Window length (decision 20) | **The ablation's window is `W` = 1500, 5 minutes (developer, 2026-12-14; ADR 0002 A20).** It stays fixed through E0–E8 (ADR 0002 B8). `W = 100` is the paper's value, not a measured one. The test split plays no part. |
| Ablation (ADR 0002 B8, decision 24) | Experiments E0–E8 (`evaluation-protocol.md`; the original E8 and E9 were dropped in ADR 0002 A16; E8 is now E7 + `net_ofi_deep`, decision 26, ADR 0002 C2), each a separate run that differs from its reference in one setting; everything else is held equal and any deviation is recorded. Started only after the P4 gate (horizon, threshold) and decisions 24 and 25. A removal check on the final set. All experiments are reported. |
| Gate before E0 | The plan for E0 (`/plan`) asks the developer for decision 24's open values (the margin, the confidence level and the bootstrap block length of the retention rule) before any ablation run starts. |
| Seeds | 5 per configuration (decision 24), a fixed seed list in config; per day, the metric is averaged over the seeds before the paired comparison; the seed spread is reported |
| Paired comparison | Selection metric directional F1 on val. A setting is kept if the per-day paired difference against its reference has a block-bootstrap confidence interval (over days) whose lower bound exceeds a margin (decision 24; the margin, confidence level and block length are the developer's values) |
| Horizon and threshold after the ablation (ADR 0002 C4) | Not before the ablation has selected a configuration. Then, if the developer wants, other horizons or thresholds (for example 5 or 15 minutes at 20 bps, 25–30 bps) with that configuration, 5 seeds each, compared on val and in the backtest net of fees; planned separately at that point. |
| Regime breakdown | Metrics per publication regime wherever a split contains both. By design that is train only; val and test lie in the 100 ms regime. |
| Training-period experiment R1 (proposed) | Train on both regimes against train on the 100 ms regime only, with identical val days, seeds and everything else equal. Optional third arm: both regimes subsampled to the same number of training days, to separate the regime effect from the data-size effect. The 100 ms-only arm trains on 2026-03-20 – 07-31 with the normalisation unchanged (ADR 0002 A17). Run on the configuration selected by the ablation. |

**Risks.**
- Wall-clock time on a laptop is unknown. Measure throughput on one real day before choosing the epoch
  budget. The ablation multiplies it: E0–E8 and the optional E3b, plus removal checks, 5 seeds
  each, about 65 training runs (decision 24), and the 5-minute window (decided) may make each run
  about 15 times longer than `W` = 100 (ADR 0002 A20); the phase-6 timing measures it. The user starts the long runs.
- Resume is equivalent, not bit-identical (accepted shortfall O5). MPS is not fully deterministic, so
  seed-for-seed identity is asserted on CPU only, and the run record names the device.
- Sequential selection on one val split makes the winner's val score optimistic. Report every
  experiment; only the frozen configuration goes to test.
**Acceptance.**
- Two smoke runs with the same seed on CPU give identical val metrics, and a different seed changes
  them. This is the acceptance test for D10.
- Prediction count equals dataset length.
- Every `ts` exists in the source day.
- Each prediction's `ts` equals the timestamp of its window's last row.
- **Saved predictions are identical under two different train-shuffle seeds for the same model and
  under shuffled batch order.** This is the acceptance test for D13/D14, and the direct test against
  N1.
- Eval refuses a label config different from the model's.
- An improvement at epoch 3 records epoch 3's metrics (N7 guard).
- Two experiments that differ in one feature setting have identical sample timestamps.
- The run record contains the full feature configuration and the parameter count.
- The validity-reviewer agent signs off.

### Phase 8: Backtest
**Goal.** An economically meaningful backtest of a prediction stream. This closes D6.
**Depends on.** Phase 2 (raw store, as-of lookup) and the `Predictions` type from phase 7. Its logic
can be built and tested on synthetic predictions as soon as `Predictions` exists.
**Moves.** `git mv trading_strategy.py hft/backtest/strategy.py`, then rewrite.

| Item | Action |
|---|---|
| Signal points (D20) | Every grid point whose window is valid (one continuous run of one block), without the label condition of the dataset's decision points; a horizon that later crosses a gap does not remove the signal. |
| Fills | A signal at `ts` fills at the first row with `ts ≥ signal ts + latency`. Buys at `ask_0`, sells at `bid_0`. Fee per side. Sizing from config. |
| Strategy | Streak rule ported as one strategy with its parameter in config; no end-of-day close; an open position at the end of the period is closed at the executable price |
| Metrics | Gross and net P&L (compounded, and labelled as such), number of trades, turnover, average holding time, win/loss/zero-move counts, max drawdown, Sharpe on daily net returns annualised on calendar days, buy-and-hold over the same period |
| Validation | Config rejects zero fee or zero latency unless `frictionless_diagnostic: true`, which marks the run `provisional` |

**Risks.** The fee for the perpetual is 11 bps a round trip, without funding (ADR 0009 A5; it was 20 bps on
spot, ADR 0003 A5).
Latency, sizing and streak length strongly drive the result and belong to the user (decision 11).
**Acceptance.** These are the acceptance tests for D6:
- An alternating strategy on a flat path loses about `n_trades × (spread + 2 × fee)`.
- With latency > 0, no fill uses a price from tick `j`.
- Buys fill at the ask and sells at the bid on a hand-built book.
- Gross and net differ when fees are non-zero.
- A strategy fed permuted predictions has a return distribution centred near the cost line. This is
  a sanity check against N1-type artifacts.
- The validity-reviewer agent signs off.

### Phase 9: Reports and visualisation
**Goal.** Figures and an HTML report built only from run artifacts. This closes D11 (plot part) and
covers N14.
**Depends on.** Phases 7 and 8.
**Moves.** `git mv V_trading_strategy_visualization.py hft/viz/backtest.py` and
`git mv model_sentiment_visualization.py hft/viz/predictions.py`, then rewrite.
`validation_and_strategy.ipynb` is replaced by one output-free viewer notebook over a run directory.

| Item | Action |
|---|---|
| Downsampling | Point limit per trace from config (min/max per bucket, so price extremes survive) |
| `hft report --run <id>` | Writes the report into the run's `artifacts/`. Its header shows `provisional` reasons, baselines and class distribution (T6, T7). |

**Acceptance.**
- A figure from a 1M-point synthetic series stays within the point limit.
- The report is regenerated from artifacts with no recomputation (R10).
- The smoke run produces a report end to end.

### Phase 10: Documentation
**Goal.** README and `docs/` describe the new layout. This closes D12.
**Depends on.** Phase 9.
**Acceptance.**
- A fresh clone reaches a green smoke run following only the README.
- `README/*.md` architecture notes are checked against the code, or deleted.
- No old metric appears anywhere as a reference value.

### 4.12 Definition of done, every phase

- The plan for the phase is approved (`/plan`), on its own branch.
- The acceptance tests above are written first, seen failing, then passing.
- `./scripts/check` is green and the smoke run is green.
- `src/` has no pandas, cuDF or CUDA references and no parameter values in code.
- For phases 3, 4, 5, 7 and 8, the validity-reviewer agent has reviewed the change.
- The status table in `known-defects.md` is updated; new findings are recorded as `open` and not
  fixed in passing.
- Commits follow Conventional Commits (`feat`, `fix`, `refactor`, `docs`, `chore`, optional scope),
  and moved literals are named in the message.

---

## 5. Dependencies and critical path

```
P0 → P1 ─┬─→ P2 → P3 → P4* → P5 ─┬─→ P7 → P8 → P9 → P10
         └─→ P6 ──────────────────┘      ↑
                                        P8 logic can start once Predictions exists
* P4 includes the minimal splits module from P5; the threshold gate (user) blocks result-producing P7 runs
```

**Critical path:** P0 → P1 → P2 → **user's bulk download** → P3 → P4 → **user sets the threshold** →
P5 → P7 → P8 → P9.

- The two user actions are the likely bottlenecks.
- P2 can be finished and tested on synthetic and sample data before the download completes.
- P3 to P5 can also be developed on synthetic data while the download runs.

---

## 6. Decisions needed

Recommendations are marked. Values are never chosen in code (`.claude/rules/config.md`).

| # | Decision | Options and consequences |
|---|---|---|
| 1 | Adopt this plan in place of `refactor-plan.md`'s phase table | **Decided 2026-12-05: yes** (ADR 0004 A1). |
| 2 | Old checkpoints and HTML reports | **Decided 2026-12-05:** `obsolete/` is renamed `legacy/`. The old `models/`, `results/` and stray output move into it locally and are ignored by git (ADR 0004 A2). |
| 3 | README now | **Decided 2026-12-05:** short README in phase 0 saying the published metrics are invalid (ADR 0004 A3). |
| 4 | Forensic check of the old trading result | A permutation test on the existing March predictions file, outside the refactor, to quantify N1 for the thesis text. Cheap if the file is available locally; needs the user's data. **Optional; the user decides whether the thesis needs it.** |
| 5 | MLflow | **Decided 2026-12-05 with the plan (§2.2, §2.3): deferred (ADR 0004 A5);** `hft runs diff` covers comparison. Reopen when comparing more than about 20 runs by `runs diff` becomes slow. |
| 6 | Windows inside one UTC day | **Decided 2026-12-08: yes.** The loss is (window + horizon) / 1 day: about 0.09 % for 20 s + 60 s, about 1 % for 20 s + 15 min; for the chosen 10-minute horizon about 0.7 % with `W` = 100 and about 1 % with `W` = 1500. Midnight is not continuous anyway (a hole of up to 3 s, `segment` restarts), one day's statistics apply to a whole sample, and splits are whole days. |
| 7 | Data and label values | **Decided 2026-12-05:** Python 3.14 (ADR 0004 A4); data root `~/hft-data`; data range 2025-05-01 → 2026-12-04 (Bybit spot); clock `ts`; ingest gap threshold 2 s; 10 levels stored. **Decided 2026-12-06:** warm-up `k` = 5 days; depth used by the model 10; gap threshold for windows and horizons 2 s; window `W` = 100 grid steps (20 s on the 200 ms grid); training stride 5 (1 s); the horizon is set at the P4 gate from the evidence. Evidence (sample days and all 583 days): steps over 2 s are 218 on 90 days (0.24 h in total), steps over 1 s are 41,269 on 371 days and are quiet, unchanged books rather than outages, so 1 s would discard valid data. Horizon 600 s and threshold 20 bps set at the P4 gate on 2026-12-12 (ADR 0003 A6). **Split design (developer, 2026-12-07):** train contains both publication regimes (200 ms before 2026-03-19, 100 ms from then on); val and test lie in the 100 ms regime, the conditions the result is claimed for. **Decided 2026-12-08:** warm-up 2025-05-01 – 05-05; train 2025-05-06 – 2026-07-31 (452 days, 135 of them in the 100 ms regime); embargo 2026-08-01; val 2026-08-02 – 09-30 (60 days); embargo 2026-10-01; test 2026-10-02 – 12-04 (64 days). Nothing from 2026-08-01 on is used for training. |
| 8 | DeepLOB input layout (N13) | **Decided 2026-12-06: per level `[ask_p, ask_s, bid_p, bid_s]`**, as the 1×2 stride-2 convolutions assume: the first pairs price with size, the second ask with bid at the same level. The rejected all-bids-then-all-asks block paired adjacent same-side levels in the second convolution. |
| 9 | LSTM dropout | None (the current effective behaviour), or real dropout on the LSTM output with a value from config. |
| 10 | Batch size | **No micro-batches and no gradient accumulation: approved with the plan (§2.2, 2026-12-05; ADR 0004 A6). Still open: batch 1,024, mean loss, lr 1e-3 (recommended).** (2026-12-15: 1,024 does not fit on MPS at `W` = 1500; the window pilot uses 256 and lr 1e-3, ADR 0006 A3.) This is what effectively ran: AdamW's update barely changes when the loss is summed rather than averaged. Or another value, chosen by the user. |
| 11 | Backtest values | Fee per side, latency, position sizing, streak length. The config refuses zeros unless the run is marked a diagnostic. **Fee decided 2026-12-12 (ADR 0003 A5):** Bybit spot, 0.1 % (10 bps) per side, taker on both legs, 20 bps a round trip; the spread is paid by filling at the ask and the bid, not added. **Still open:** latency, sizing, streak length. **2026-12-16 (decision 37):** the perpetual's taker fee, 11 bps a round trip, without funding; the developer confirms it in their account (ADR 0009 A5). |
| 12 | Trades source | Defer until a model needs traded volume. The order book archive has no trades; a second source would be needed. Traded volume and the aggressor side are among the strongest short-term signals, so this is the largest remaining source of information. Whether Bybit's public archive has spot trades for the whole period is unverified; checking it is a small task the developer can ask for. A new source means a new ADR and an ingest extension. **Decided 2026-12-16 (developer, decision 39):** Bybit's archive has every trade of the perpetual with the aggressor side (ADR 0009 B). |
| 13 | Time base for features and labels (phase 3) | **Decided 2026-12-06: one fixed 200 ms grid for every day; the value at grid point `g` is the book after the last row with `ts ≤ g`.** Evidence: 87.5–99.9 % of 200 ms intervals contain a row on the sample days, while a 100 ms grid is only about half filled before 2026-03-19. The 100 ms data contains every 200 ms state, so the period is homogeneous and a window of N steps is always N × 200 ms. Rejected: per-message rows with time-only windows (a fixed row count would mean different durations), and restricting the period to one side of the switch. |
| 14 | `norm_scope` (phase 3) | **Decided 2026-12-07: per kind.** The level block gets one mean/std pair for all prices and one for all sizes, for every price representation: a single shift and scale keeps the levels in order and the distances between them in proportion, whereas per column would shift each level to mean 0 and erase the ladder. Every auxiliary column gets its own pair. |
| 15 | Zero or near-zero σ (phase 3) | **Decided 2026-12-08.** The level block (per kind) fails the stage on σ = 0 or a non-finite σ, which only broken data can cause. Each enabled auxiliary column is scaled by `max(std, sigma_floor[col])`, with a floor in its own unit (messages, ms, BTC, …), because auxiliary columns can legitimately be (nearly) constant: `update_count` with perfectly regular publication, `book_age_ms` with messages exactly on the grid. Config validation requires a floor for every enabled auxiliary column. A day on which a floor binds is recorded in its statistics and in the stage report. A floor rather than "set the column to 0", because it also covers a tiny non-zero σ. **Still open: the floor values**, which the developer sets from the phase-3 report: per column, the distribution of the 5-day rolling σ (the value the floor is compared with) next to the single-day σ, on **train days only**. **Floor values (2026-12-08, ADR 0002 A18):** for each model auxiliary column, 0.5 × its smallest 5-day rolling σ on train days, written into config as a number in phase 5. Values: `mid_return` 5.6·10⁻⁶, `obi_l1` 0.250, `obi_l10` 0.176, `net_ofi` 0.088 BTC, `absolute_ofi_sum` 0.078 BTC, `net_ofi_deep` 0.179 BTC (A19). **In config since 2026-12-12 (ADR 0005 A4):** these rounded values, all six always. |
| 16 | Price and volume representation (phases 3, 6, 7) | **Replaced on 2026-12-07 by the developer's requirement (ADR 0002 B5–B6):** price `raw`, `ticks` or `bps`; volume `raw` or `log1p`; one representation per trained model, never combined. Absolute USD distance is not a separate option (it equals ticks under the z-score). The first version, a `lob_relative` bundle of relative prices, log sizes, returns and imbalances, is withdrawn because it changed several things at once. Which representation is used is decided by experiments E0–E4. |
| 17 | Auxiliary features (phases 3, 6, 7) | **Replaced on 2026-12-07 by the developer's requirement (ADR 0002 B2–B4, B7):** `mid_return`, `obi_l1`, `obi_l10`, `net_ofi`, `absolute_ofi_sum`, `update_count` and `book_age_ms`, each optional. OFI is per message with the full Cont–Kukanov–Stoikov definition, computed before resampling. The auxiliary block bypasses the level convolutions and joins before the LSTM. Inclusion is decided by experiments E3 and E5–E9 (now E3 and E5–E8, ADR 0002 A16 and C2). **Narrowed on 2026-12-08 (ADR 0002 A16):** `update_count` and `book_age_ms` are diagnostics only; the model's auxiliary columns are `mid_return`, `obi_l1`, `obi_l10`, `net_ofi` and `absolute_ofi_sum`. **Extended on 2026-12-11 (decision 26):** plus `net_ofi_deep`. |
| 18 | Horizon candidates for the P4 evidence | **Decided 2026-12-08 (ADR 0003 A1): 5 s, 10 s, 30 s, 1 min, 2 min, 5 min, 10 min, 15 min.** Evidence on 12 train days: median \|r\| 0.16 bps at 5 s, 2.11 at 1 min, 8.46 at 15 min; exact zeros 47 % at 5 s; at most 1.1 % of samples lost at 15 min. Rejected: up to 1 h (2.3–4.5 % loss); short only (1–60 s). **Also decided (ADR 0003 A2, A4):** the evidence shows round-trip cost levels of 2, 5, 10 and 20 bps (reference lines only; decision 11 stays open), and the threshold is a fixed number in bps whose per-day class-balance spread the evidence shows; a volatility-scaled threshold is a later decision only if that spread calls for it. The developer picks one primary horizon and the threshold at the gate. |
| 19 | Decision-point sampling (phase 5) | **Decided 2026-12-08 (ADR 0003 A3): training uses `stride` with a new seeded random offset per epoch; val, test and the backtest use every valid grid point.** Neighbouring decision points share 99 of 100 window rows and almost all of the horizon, so a fixed stride loses little per epoch, and the moving offset lets every point serve over the epochs. Evaluating every point matches a live system that decides every 200 ms. Rejected: a fixed stride everywhere, as in the original code. **Clarified 2026-12-12 (ADR 0005 A2):** the offsets of each cycle of `stride` epochs are a seeded permutation of `0 … stride−1`, applied to the grid position since midnight, so every cycle uses every valid point exactly once; independent draws were rejected. |
| 20 | Window length and multi-scale input (phases 6–7) | **`W` = 100 now (decided); compare other lengths on val later, and consider a coarse second branch (for example 1 s aggregates over the last minutes) only after the single-scale model has a val result (recommended).** 20 s of history captures the fast order book signals but not the slower context (volatility regime, trend). Or keep the single 20 s window throughout. After the ablation, not during it: a second branch is an architectural change (ADR 0002 B7). **Updated 2026-12-12 (developer, ADR 0002 A20):** the only longer context considered is a longer window on the same 200 ms grid; a coarser grid and a multi-scale branch are dropped. Candidate: 5 minutes, `W` = 1500. `W` becomes a config value in phase 5; in phase 6, before E0, the training time of one run is measured with `W` = 100 and `W` = 1500, and the developer then sets the window of the ablation. Measured (train days, 2026-12-12): full-window share of usable grid points on the 452 train days: 99.97 % with `W` = 100 and 99.56 % with `W` = 1500 (200 ms regime 99.62 %, 100 ms regime 99.44 %); the worst day, 2026-04-26, keeps 99.59 % and 94.34 %. **2026-12-12 (ADR 0005 A3):** `W` = 100 in the real config until the phase-6 timing; the code is tested with 100 and 1500. **Decided 2026-12-14 (developer, ADR 0002 A20): `W` = 1500 for the ablation**, once the data path no longer limited it (ADR 0005 A10: an epoch's data path about 15 minutes on one thread, 5.5 on four); the real config holds 1500; the phase-6 timing measures the time per run at 1500. `W` is a modelling choice, not an architectural one: changing it changes no cache and no row preprocessing (developer, 2026-12-15; ADR 0005 A10, F). **Open again 2026-12-15** until the window pilot (decision 33): a training run at `W` = 1500 costs about 13 times one at 100. |
| 21 | Publication-regime handling (phase 3) | **Finalised after the split dates (developer, 2026-12-07); the split dates were set on 2026-12-08.** The switch on 2026-03-19 doubles the message rate, so `update_count`, `absolute_ofi_sum` and `book_age_ms` may shift. The full-period diagnostic only documents the switch. The comparison that decides comes from **train days only**, which contain both regimes by design (decision 7), and the choice is judged on val. **Measure first (recommended):** the regime report shows each column before and after the switch, raw and normalised. Then choose per column: use it as is; express `update_count` as a share of the interval's publication capacity (1 message before the switch, 2 after); make 2026-03-19 … 03-23, whose statistics span the switch, warm-up again (about 1 % of days); or leave the column out. **Decided 2026-12-08 (ADR 0002 A17): no special handling.** The switch is a service restart at 06:59:30.958 UTC on 2026-03-19, so no grid interval spans it, and the model's inputs show no shift beyond ordinary day-to-day variation on train days. Warm-up again and capacity rescaling were chosen, then withdrawn once the two regime-dependent columns left the model inputs. |
| 22 | Edge rule (phase 3) | **Decided 2026-12-08: drop the first grid point of every block, for every configuration.** Its interval may hold the block's first message, whose OFI is undefined, and its `mid_return` needs a point from another block. The same rule for all configurations keeps one sample set, which the paired comparison needs. Cost: one point per block, a few hundred in all. |
| 23 | Feature storage (phases 3, 5) | **Decided 2026-12-08 (ADR 0002 A9).** One representation-independent, un-normalised grid cache of `.npy` memmaps: every grid point; `ts`, `block`, 20 prices as int32 ticks, 20 sizes as float32, `net_ofi`, `absolute_ofi_sum`, `update_count`, `book_age_ms`. 46 columns, about 47 GB (since decision 26: plus `net_ofi_deep`, 47 columns, about 83 MB a day, about 45 GiB). Mid, `mid_return`, OBI and every representation are computed when read, and the z-score uses per-day statistics computed in one pass for all representations. `.npy` rather than Parquet, because training reads random windows from about 37 GB of train days with 24 GB of memory (since decision 29 as amended: chunks of 64 days preloaded into RAM; `.npy` stays, it loads at about 3.7 GB/s). Rejected: one normalised cache per experiment (about 40 GB each). |
| 24 | Ablation protocol (phase 7) | **Decided 2026-12-08 (ADR 0002 A14):** selection metric directional F1 on val, with log-loss, macro F1, MCC and the backtest reported; retention by paired per-day difference with a block-bootstrap interval over days whose lower bound must exceed a margin; 5 seeds per configuration; one primary horizon from the phase-4 gate; "selected" for E4+ = best of E0–E3, optional E3b. **Still open:** the margin, the confidence level and the block length. About 70 training runs in all; the time per run is measured first. With E8 and E9 dropped (A16): about 60 training runs. With the deep-OFI experiment E8 (decision 26, ADR 0002 C2, approved 2026-12-12): about 65. |
| 25 | Reference architecture (phases 6–7) | **Decided 2026-12-08: restore the paper's temporal 4×1 convolutions** (checked against the paper, ADR 0002 A15). **25a, decided 2026-12-08:** also the paper's 16 filters in the convolution blocks and its three-branch Inception@32 (96 channels), instead of the code's 32 filters and four-branch 32-channel Inception. Training settings stay with decisions 9 and 10. |
| 26 | Deep order flow (phases 3, 7) | **Decided 2026-12-11 (ADR 0002 A19):** one scalar auxiliary column, `net_ofi_deep`: per message, the Cont–Kukanov–Stoikov OFI of each level 1–9 (the best level excluded), summed without weights; per 200 ms grid interval, summed like `net_ofi`. One more float32 cache column (about 1 GB); the `features` stage is rebuilt once. Rank-based, as in Xu, Gould and Howison (2019): a best-price move re-indexes the deeper ranks and adds their whole size (6.9–8.2 % of grid steps on two train days). **Rejected by the developer:** further OBI variants and the vector-valued multi-level OFI. **Approved 2026-12-12 (C2, C3):** ablation experiment E8 = E7 + `net_ofi_deep`, reference E7; feature-report evidence on its correlation with `net_ofi` and on the re-indexing share. **σ floor decided 2026-12-12: 0.179 BTC** (A18 rule; confirmed on the clean run `20261212T120755Z-0554c0`). |
| 27 | Calibration of the probabilities (phases 7, 8) | **Decided 2026-12-12 (ADR 0002 A21):** every evaluated model reports, per class, a reliability table and the expected calibration error, next to log-loss; not a selection metric. **Later, open:** a confidence cut-off for trading in the backtest (phase 8, chosen on val) and any recalibration. |
| 28 | Config sections and cache keys (phase 5) | **Decided 2026-12-12 (ADR 0005 A1):** one module per config section under `hft.sections`; a stage's key covers the modules of the sections it declares, and no stage hashes `hft.config`. Every stage key changes once (one rebuild with identical values); later sections change no existing key. Rejected: a rebuild in every phase that adds a section. |
| 29 | Dataset config (phase 5) | **Decided 2026-12-13 (ADR 0005 A5):** one `dataset` section with `window`, `train_stride`, `price`, `volume`, `aux` and `sigma_floor`; one seeded global shuffle over the train days per epoch (a day-chunked shuffle only if the measurement shows the disk is the bottleneck). **Amended 2026-12-13 (developer, ADR 0005 A8):** the disk was the bottleneck (global shuffle 5.3 h per epoch of the data path for E0); training reads a seeded permutation of the train days in chunks of 64 days, each read into RAM before use (`preload`) and shuffled within the chunk; no prefetch (gain ≤ 1.6 % for twice the memory). Measured: E0 95,249 samples/s (6.8 min per epoch), max input 42,442 (15.2 min), footprint 8.6 GB. The chunk size is the config value `dataset.train_chunk_days` (64), the largest chunk: the days are split into ⌈n / 64⌉ chunks as evenly as possible (452 train days: 4 × 57 and 4 × 56; developer, 2026-12-14); evaluation stays in time order. Rejected: memmap chunks (28–39 % slower for E0), 8 days (weaker mixing for 1–2 min per epoch), 128 days (not measured with preload). |
| 30 | Data-path measurement (phase 5) | **Decided 2026-12-13 (ADR 0005 A6):** `hft bench-data`, a tracked run; windows 100 and 1500, batch sizes 256 and 1024, sequential and shuffled order over the same decision points (same stride), inputs E0 and `bps`/`log1p`/all six auxiliary columns, 50 batches per setting; samples/s, MB/s, latency p50/p95/p99, peak memory (`ru_maxrss` in bytes), estimated epoch and val-pass time of the data path, hardware, active inputs. |
| 31 | Chunked-shuffle measurement (phase 5) | **Decided 2026-12-13 (ADR 0005 A7):** `hft bench-chunks`, a tracked run; strategies memmap, preload and prefetch (double buffering); chunks of 8, 16, 32, 64 and 128 days, `W` = 100, `B` = 1024, stride 5, inputs E0 and the six-aux input; 3 repetitions with seeded draws of train days, 3 consecutive chunks each; an 8 GB budget for chunk data held at once (settings over it are skipped); every setting starts with its files evicted from the page cache; the production data path stays unchanged until the results are reviewed. Pilot (`C` = 8): run `20261213T153456Z-e0dee1`. Full run `20261213T161931Z-b26d32`, stopped by the developer after repetition 0 (the 8 GB was meant as a target, not a skip limit; 6 settings were skipped); results in ADR 0005, they led to the amendment of decision 29. |
| 32 | Parallel and asynchronous batch preparation (phases 5–7) | **Decided 2026-12-13 (developer, ADR 0005 A9):** phase 5 benchmarks batch preparation on 1, 2, 4 and 8 threads that share the preloaded chunk (shared memory, no multiprocessing), data only; if they scale poorly, `read()` is vectorised over the chunk first. Phase 6 measures asynchronous preparation (a bounded queue while the model step runs) with and without overlap; phase 7's trainer uses it. Recorded: end-to-end throughput, batch latency p95/p99, queue starvation, GPU idle time (phase 6–7), CPU time. Float64 intermediates and byte-identical, ordered batches for any thread count. Excluded: free-threaded Python, MPS preprocessing, a torch `DataLoader` with worker processes. **Benchmark values (developer, 2026-12-14):** `hft bench-threads` with threads 1, 2, 4, 8 and an inline reference (no pool) in every repetition, `queue_depth` 16, 2 chunks per setting, 3 repetitions; `ThreadPoolExecutor` with at most `queue_depth` batches submitted. **Measured 2026-12-14** (run `20261214T163504Z-576a6f`): 2 threads about 1.5×, 4 no gain, 8 slower; GIL-bound at `W` = 100. **Decided 2026-12-14 (developer, ADR 0005 A10):** instead of vectorising `read()` across days (20–25 % at `W` = 100, nothing at 1500), `load_chunk` normalises every row once on the producer threads and a batch gathers its windows; bitwise the same; about 12–13× faster inline; at `W` = 1500, 4 threads 125 thousand samples/s, peak about 8.4 GB over a 2.5 GB base. **Measured 2026-12-15** (run `20261214T232441Z-b26595`, after A10, `W` = 1500): six-aux input 48.8 / 94.8 / 158 / 203 thousand samples/s inline-or-1 / 2 / 4 / 8 threads, E0 85 / 165 / 246 / 245 thousand; footprint 8.2 → 11.8 → 14.2 GB (inline, 4, 8 threads); memory-pressure warnings of 0.5–3.2 s on 4 threads in 2 of 6 settings and on 8 threads in all 6, swap grew once (243 MB, 8 threads); a slow consumer's queue (283 MB a batch) is not measured. **Proposed (Claude, 2026-12-15):** 4 threads and `queue_depth` 8 as phase 6's starting values, 2 threads if the model consumes less than about 90 thousand samples/s, 8 threads rejected. **Set 2026-12-15 (developer):** `dataset.threads` 4 and `dataset.queue_depth` 8 as phase 6's starting values (required config values, no code default). **Open:** their confirmation by the phase-6 timing. |
| 33 | Window pilot (phase 6) | **Decided 2026-12-15 (developer, ADR 0006 A1–A6):** before the ablation, a 2 × 2 pilot of lookback (20 s, 5 min) and resolution (200 ms, 3 s) with DeepLOB on E0: A 100 × 200 ms, B 7 × 3 s, C 1500 × 200 ms, D 100 × 3 s; identical decision points, batches, initial weights and 4 epochs at stride 300, `B` = 256, 3 seeds; val only; log-loss as the paired daily difference; 3–4 hours. Reopens decision 20 until its result; the coarser spacing that ADR 0002 A20 rejected is tested, not adopted. Rehearsal `20261215T151339Z-707224`: 2.77 hours projected. **Run 2026-12-15 (`20261215T155114Z-d45fdc`, ADR 0006 E):** D − A inconclusive; C best on log-loss, through the move part alone; direction AUC 0.51–0.53; no signals. Decision 20 still awaits the developer. |
| 34 | Asymmetric utility and directional clusters (phases 6–8) | **Decided 2026-12-15 (developer, ADR 0006 A7–A9):** next to the point metrics, a utility matrix (correct +1, missed −0.1, signal on FLAT −1.3, opposite −3.6, from the train moves net of the fee), confidence–coverage curves, causal clusters on 1, 5, 10 and 15 minutes, and a success gate that a FLAT-only model cannot pass. Training stays cross-entropy; everything is computed from stored probabilities. Confirmed the same day: the gate reads the 5-minute scale at `p < 0.05`, 60 s episode gap, 10 calibration bins; and three stricter rules after the validity review (ADR 0006 D, W1–W3): a verdict must also exceed the seed noise, clusters must beat the null on the hit rate too, signals must be sharper than the baselines at equal coverage. |
| 35 | Horizon pilot before the ablation (phase 6) | **Decided 2026-12-15 (developer, ADR 0007 A1–A5):** variant A of the window pilot at 10 s, 30 s, 1, 2, 5 and 10 minutes, each with the 1/3 quantile of train `\|r\|` as threshold, 3 seeds, against `obi_l1`, `obi_l10`, `net_ofi`, `net_ofi_deep` and a logistic regression on the six auxiliary features; the question is whether DeepLOB orders the direction within a day better than every one of them. Every horizon is judged on its own; a neighbouring yes is reported, not required. Brings forward what ADR 0003 A6 and ADR 0002 C4 deferred until after the ablation; `labels` stays at 600 s and 20 bps until decided. **Run 2026-12-15 (`20261215T211821Z-08b7c2`, ADR 0007 E):** not shown at any horizon; the logistic regression is better at 2, 5 and 10 minutes. |
| 36 | Clusters on a relative scale (phases 6–8) | **Decided 2026-12-15 (developer, ADR 0007 A6, B1–B6):** scores are measured against their previous 5 days (median, MAD), a vote is a deviation of 1; consistency and correctness stay apart, joined by the agreement-weighted gross return above a shuffled-days null; compared with isolated votes, also at equal strength. The absolute rule and the gate of decision 34 stay. **2026-12-16:** its ranking of the probabilistic scorers is to be fixed first (D21). |
| 37 | Market, exchange and granularity | **Decided 2026-12-16 (developer, ADR 0008 A):** the perpetual future on Binance instead of Bybit spot, for the lower fees; second-based data instead of the 200 ms grid; the Bybit spot experiments stop. **Changed the same day (developer, ADR 0009 A):** Bybit's linear perpetual instead of Binance, whose only free order book is incomplete; a 1-second grid over a per-message store; period 2025-05-01 – 2026-12-14; splits as before with the test split to 12-14; 11 bps a round trip. |
| 38 | Trading horizon | **Decided 2026-12-16 (developer, ADR 0008 A4):** at least 5 minutes, ideally 10; the objective is not moved because shorter horizons are easier to predict, 10 s is a reference only. **Open:** 5, 10 or both, and the threshold, from the new data's train days (K1). |
| 39 | Trades | **Decided 2026-12-16 (developer, ADR 0009 A7):** Bybit's trades of the perpetual join the book before K2, as a store of their own, summed to buy and sell volume per second. |
| 40 | Spot data | **Decided 2026-12-16 (developer, ADR 0009 D):** deleted after the rehearsal; manifests, reports and runs stay. |
| 41 | Order of the experiments | **Decided 2026-12-16 (developer, ADR 0009 E):** K1–K6; simple models first, a network only if they show a direction signal. |

---

## 7. Cross-cutting risks

| Risk | Effect | Mitigation |
|---|---|---|
| Corrected labels show little or no edge over baselines | The thesis result changes | Expected under refactor rule 2. The baselines and per-day spread make a null result reportable rather than a failure. |
| Thesis deadline versus a 10-phase plan | Pressure to skip ahead to training | The ordering guarantees that the first trained number is valid. If time is short, P9 and P10 shrink; P3–P5 and P7's alignment tests do not. |
| No direction signal at 5–10 minutes on the perpetual either (ADR 0009 B) | No profitable strategy | K2 asks it with simple models first; a cleanly measured negative result is a possible outcome |
| Laptop training throughput | Long runs, interruptions | Measure on one real day in P7 before choosing budgets; checkpoint and resume; `caffeinate` in the documented command |
| Scope creep in the runner | Weeks spent on infrastructure | Ordered list, three JSON files, no plugin system; anything more needs a named requirement |
| Real data contradicts assumptions (schema, timezone, duplicate rate) | Rework in P2/P3 | Inspect the first real day before P3 starts; update `data-contract.md` from observation |
| The model learns the publication regime instead of the market | Spurious gains from regime-dependent inputs | `update_count` and `book_age_ms`, which encode the regime, are diagnostics only (ADR 0002 A16); regime report (P3); per-regime metrics on train (P7) |
| Over-selection on val | The selected configuration looks better on val than it is | Fixed protocol before E0 (decision 24), all experiments reported, a single final test |

---

## 8. Conflicts with earlier text (resolved 2026-12-07)

| # | Earlier text | Conflict | Resolution |
|---|---|---|---|
| 1 | Feature sets `lob_zscore` and `lob_relative`; `DataSpec.feature_set` | `lob_relative` changed price, volume and auxiliary inputs at once; no attribution possible | Retired. A configuration is `(price, volume, aux)`; `DataSpec` has those three fields. E0 equals the former `lob_zscore`. |
| 2 | OFI as "size added or removed at the best bid minus the same at the best ask" | Ignores best-price moves | Full Cont–Kukanov–Stoikov definition (`data-contract.md`) |
| 3 | Mid **log** return per grid step | The developer's requirement uses the simple return | Simple return `mid[t]/mid[t−1] − 1`. At these sizes the two differ by about `r²/2` (below 10⁻⁸), so nothing else changes. |
| 4 | `modelling-logic.md`: non-level columns join before the LSTM | — | Kept, now for every auxiliary column, with the alignment and parameter-count rules |
| 5 | One normalised cache per feature set (40 GB each); stored `mid.npy` and auxiliary columns | Disk does not allow one per experiment; derivable columns would duplicate the truth | Decision 23: one un-normalised cache; mid, `mid_return` and OBI computed when read |
| 6 | Phase 7: "trained once per feature set" | Superseded by the ablation sequence with seeds | Phase 7 table; decision 24 |
| 7 | `evaluation-protocol.md`: significance from the across-day spread | The spread is not a formal test | Paired per-day comparison with a dependence-aware method (decision 24); the spread stays as a stability measure |
| 8 | Phase 6 paper check "record as open finding" | An unresolved architecture question would change the reference mid-sequence | Decision 25, resolved before E0 |
| 9 | Decision 20 (multi-scale branch) | Would add architecture during the representation study | Dropped 2026-12-12 (ADR 0002 A20); the only longer context is a longer window on the 200 ms grid |
| 10 | One `sigma_floor` for every column | A single value applies to columns in different units, can make USD distance and ticks differ, and hides a broken book | Decision 15: no floor on the level block (σ = 0 fails), a per-column floor for auxiliary columns, binding days recorded |
| History still holds 66 MB of artifacts | Slow clones | Accept, or the user explicitly asks for a history rewrite (never done unasked) |
