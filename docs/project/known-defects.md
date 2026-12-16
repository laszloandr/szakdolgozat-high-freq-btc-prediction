# Known defects in the existing code

Each entry says what is wrong, what the new code must do, and how to prove it. Line numbers refer to
the files at commit `490027e` (`git show 490027e:<path>`). Verify the evidence yourself before acting on an entry; if
the code does not match the description, stop and tell the user.

D1–D13 were checked against the code in `discovery-report.md`. Where that report contradicted an
entry, the entry has been corrected (D4, D6, D8, D9, D13). D14–D18 are defects that the report found
and this list had missed. D19 was found in the 2026-12-08 check against the paper (ADR 0002 A15). D20 was found by the
phase-5 validity review (2026-12-13, ADR 0005 C). D21 was found on 2026-12-16 while the horizon pilot was read (ADR 0007 E).
The Phase column refers to `implementation-plan.md` §4.

## Status

| ID | Title | Severity | Phase | Status |
|---|---|---|---|---|
| D1 | Normalisation looks ahead | critical | 3, 5 | done (phase 3: `stats_for(D)` merges D−k…D−1 only, with perturbation tests; phase 5: applied by `WindowDataset` once per row of a loaded chunk, or per window from the memmaps, both through one function and bitwise equal (ADR 0005 A10), equal to a direct computation, rows after `t` and later days change nothing; phase-5 validity reviews passed, ADR 0005 C–F; closed by PR #7, merged 2026-12-15) |
| D2 | Labels computed from z-scored prices | critical | 4 | done (phase 4, PR #6: `hft.labels.forward` takes integer half-ticks and block ids only; acceptance tests in `tests/test_labels.py`) |
| D3 | Windows and horizons ignore gaps and irregular sampling | high | 2, 3, 5 | done (phase 2: per-day gap counts, `segment` and `valid` in the ingest; phase 3: block ids and the 200 ms grid with the edge rule; phase 4: labels are −1 when the horizon leaves the block or the day; phase 5: `WindowDataset` keeps every window in one continuous run of one block, acceptance tests in `tests/test_windows.py` and `tests/test_chunks.py`; phase-5 validity reviews passed, ADR 0005 C–F; closed by PR #7, merged 2026-12-15) |
| D4 | No embargo; validation doubles as test | high | 5, 7 | in progress (phase 5: embargo check in config, no train window or horizon reaches the embargo, test guard on the dataset, AST guard on `allow_test`; phase 7: model selection on val, `eval --final`) |
| D5 | Label threshold was only ever applied to z-scores | high | 4 | done (phase 4, PR #6: legacy α in config as a comment; `label_report` evidence from train days, run `20261212T120755Z-0554c0`; the developer set 20 bps at 10 minutes on 2026-12-12, ADR 0003 A6) |
| D6 | Backtest ignores costs, spread, latency | high | 8 | open |
| D7 | Raw files overlap; `origin_time` unreliable | medium | 2 | superseded (the lakeapi/Binance source is gone; the Bybit ingest writes one file per day with `ts` as the clock and sequence checks) |
| D8 | Import-time CUDA side effects and CUDA-only code paths | blocker on macOS | 1, 6 | in progress (phase 1: `hft.device`, import-silence and forbidden-pattern tests; phase 6: `hft.models.deeplob` runs on CPU and MPS, acceptance tests in `tests/test_deeplob.py`; phase 7: `hft.eval` complete) |
| D9 | Duplicated and dead code, hard-coded paths | medium | 0, 1 | in progress (phase 0: duplicate and nested directory removed; phase 1: all paths from `run.data_root`, acceptance test in `tests/test_hygiene.py`; the old root scripts keep their paths until they are moved) |
| D10 | No config, no seeds, no tests; docs and code disagree | medium | 1, 6, 7 | in progress (phase 1: validated config, `set_seed`, tests; reproducibility acceptance test in phase 7) |
| D11 | Artefacts in git; plots embed every tick | medium | 0, 9 | in progress (phase 0: artifacts untracked; phase 1: test that no tracked file exceeds 1 MB; plots in phase 9) |
| D12 | Documentation describes a WSL/RAPIDS setup | low | 0, 10 | in progress (phase 0: short README; phase 1: setup and smoke run in the README; full docs in phase 10) |
| D13 | Validation round-trips through a temp parquet and couples to the training loader | medium | 7 | open |
| D14 | Predictions are permuted in time and stamped one window early | critical | 5, 7 | in progress (phase 5: every sample carries its decision time `ts[j]`, label/feature alignment checked; phase 6: stored predictions carry the times of their batches and are refused if they differ from the points', `hft.eval.predictions`; phase 7: the final evaluation) |
| D15 | float16 storage makes raw prices infinite | high | 3, 4 | done (phase 3: cache prices as int32 ticks, sizes float32, mid float64 from ticks; phase 4, PR #6: labels from int64 half-ticks) |
| D16 | Evaluation parameters are not bound to the trained model | medium | 6, 7 | in progress (phase 6: a model is saved with its `DataSpec` and label config and refuses other data; phase 7: the label check in `eval`) |
| D17 | Failures are swallowed and output looks complete | medium | 1 (rule), all | in progress (phase 1: runner records failures and writes no output; hygiene test forbids swallowed exceptions and global warning filters) |
| D18 | Feature column layout is implicit | low | 3, 6 | in progress (phase 3: layout fixed in `represent.level_block`, columns written to `meta.json`; phase 6: the level stack's shape fixes 4 columns per level) |
| D19 | DeepLOB differs from the paper: no temporal convolutions | high | 6 | in progress (fixed 2026-12-15 in `hft.models.deeplob`: layer list, parameter count and receptive field in `tests/test_deeplob.py`; closed with the phase) |
| D20 | The backtest's signal set would depend on label existence (look-ahead by selection) | high | 8 | in progress (phase 6: `WindowDataset(labelled=False)`, used by the pilot's predictions and clusters; phase 8: the backtest; found by the phase-5 validity review, 2026-12-13) |
| D21 | The horizon report's ranking ignores P(FLAT) | medium | 6 | open (to be fixed before the relative clusters or the strongest share are used again, ADR 0008 D) |

Update the Status column (`open` → `in progress` → `done (<commit>)`) at the end of each phase.

---

## D1 — Normalisation looks ahead

**Evidence.** `II_preprocessing_normalize_data.py`, `process_parquet_files`: line 319 calls
`update_rolling_stats` with the *current* file, and line 330 normalises that same file with the
resulting statistics. Each file covers about 15 days and only the last `window_days` (5) days are
kept, so the first days of a file are scaled with the mean and std of days that come after them.

**Required behaviour.** Statistics for day `D` use days strictly before `D` (`data-contract.md`,
"Causal normalisation"). Granularity is the day, not the file. Warm-up days produce no features.

**Acceptance tests (`tests/test_causality.py`, `tests/test_normalize.py`).**
- Build 8 synthetic days. Compute features. Multiply all prices of day 6 onward by 10. Features of days
  ≤ 5 are bit-identical.
- Statistics for day `D` equal a direct computation over days `D-k..D-1`.
- Requesting features for a day without `k` prior days raises a clear error (or yields nothing).

## D2 — Labels computed from z-scored prices

**Evidence.** Training loads *normalised* files (`deeplob_optimized.load_book_chunk` →
`gpu_loaders.GPUCachedDataset`). `gpu_loaders.py` line 117 builds the mid price from the normalised
`bid_0_price`/`ask_0_price`, lines 120–121 cast to `float16`, and lines 188–189 compute
`r = (mid[j+h-1] - mid[j-1]) / mid[j-1]` and threshold it with `alpha`. A relative change of a z-score
is not a return: it explodes near zero and flips sign for negative values. The class balance shifting
from 51 % FLAT (validation report) to 19 % FLAT (March report) is consistent with this.

**Required behaviour.** Labels from raw Float64 mid with a time horizon, per `evaluation-protocol.md`; horizon
and threshold from config.
Normalised arrays are never passed to label code; enforce it by type or by function signature.

**Acceptance tests (`tests/test_labels.py`).**
- Labels are identical for two feature caches built with different normalisation settings.
- Hand-built price path with known forward returns yields the expected classes at the boundary
  (`r` just above / below the threshold).
- Changing prices after `t + horizon` does not change the label at `t`.
- A sample whose horizon runs past the end of data or across a gap gets `-1`.

## D3 — Windows and horizons ignore gaps and irregular sampling

**Evidence.** `gpu_loaders.py` line 140 concatenates all files into one tensor; `_prepare_indices`
enumerates every position with no timestamp check. Timestamps are not loaded at all. Sampling is
irregular (0.04–6 s between snapshots, gaps over 10 s observed), so a window or horizon counted in ticks
covers a variable amount of time and can span a hole or a file boundary.

**Required behaviour.** Gap mask from `hft.data.gaps`. A window or horizon that spans a gap, crosses a
`segment` boundary, or touches a row with `valid = false` is invalid. The horizon is a duration. See
`data-contract.md`. On the Bybit data the issue persists: 200/100 ms push grid, quiet intervals
skipped, 218 gaps over 2 s, and 29 days with several segments over the full period.

**Acceptance tests.**
- Synthetic day with a 30 s hole: no dataset sample has a window or horizon covering the hole.
- Synthetic day with two segments: no window or horizon crosses the boundary; rows with
  `valid = false` are never inside a window or horizon.
- Every returned window has strictly increasing timestamps and no step above the configured gap
  threshold.
- Dataset length equals the count computed independently from the mask.

## D4 — No embargo; validation doubles as test

**Evidence.** `gpu_loaders.create_gpu_data_loaders` line 237 splits by fraction of the sample index;
adjacent train and validation samples share window and horizon rows. The trainer selects the best
checkpoint on that validation set (`III_…py` lines 399–419), and the README reports those numbers as
the "test" result. A separate out-of-sample evaluation on 2025-03-05 → 03-10 exists (`IV_validation`;
training covers 2024-11-01 → 2025-02-28). It is not clean: its file is normalised with its own future
statistics (D1), and its labels have the D2 artifact.

**Required behaviour.** Date-based splits and embargo read from config and validated, test split
guarded (`evaluation-protocol.md`). Model selection on val only.

**Acceptance tests.**
- No timestamp used by any train sample (window or horizon) is within the embargo or later.
- `hft.datasets.splits.days(cfg, Split.TEST)` and the phase-5 `WindowDataset` for `Split.TEST` raise
  without `allow_test=True`.
- A grep-style test asserts `allow_test=True` appears only in the `eval --final` code path.

## D5 — Label threshold was only ever applied to z-scores

Consequence of D2. The threshold in the code was never applied to real returns, so its value carries
no information about a sensible class balance on raw prices; applied unchanged to raw returns it may
put nearly every sample in one class.

**Required behaviour.** Move the value to config unchanged (refactor rule 5). After D2 is fixed,
produce the evidence described in `evaluation-protocol.md` ("Label") on the train split and present it. The
user sets the value. Do not start training runs meant as results before that.

**Acceptance.** A short report of the `label_report` stage (`cache/label_report/<key>/report.md` and
`report.json`): distribution of `|r|` at the configured horizon, class balance for a range of
candidate thresholds, median spread in the same units — all from train days only (assert no val/test
day is read).

## D6 — Backtest ignores costs, spread and latency

**Evidence.** `trading_strategy.py`: entries and exits both use `raw_price` (lines 146–181), which
`IV_validation.py` line 170 fills with `ask_0_price`; no fee term anywhere; a signal trades on the
same row that produced it. Open positions are force-closed at the **last row of the same calendar day**
(lines 180–192), although the market has no sessions. The "close at the first price of the next day"
block (lines 105–123) is unreachable, because every day already ends flat. Sharpe is `sqrt(252)` times
the mean/std of daily sums (line 238). "Total return" is a simple sum of trade returns (line 233),
compared with a compounded buy-and-hold. Zero-profit trades count as losses (line 230).

**Required behaviour.** Backtest rules from `evaluation-protocol.md`; fee, latency and sizing from config.

**Acceptance tests.**
- A strategy that alternates long/short every tick loses approximately `n_trades x (spread + 2 x fee)`
  on a flat price path.
- With non-zero latency, a signal at tick `j` never fills at a price observed at tick `j`.
- Buys fill at ask, sells at bid, on a hand-built book.
- Gross and net P&L are both reported and differ when fees are non-zero.

## D7 — Raw files overlap; `origin_time` unreliable

**Evidence.** The downloaded file names share boundary dates (`…_20241001_20241015`, `…_20241015_20241031`),
so boundary days can appear twice. The quality notebook output shows `origin_time` starting at
`1970-01-01`.

**Required behaviour.** Superseded on 2026-12-05: the lakeapi/Binance source was replaced by Bybit's
archive, which is fetched one day per file. The Bybit ingest has `ts` as the only clock, checks the
update-id and sequence continuity, and records per-day results in a manifest (`data-download.md`).
The defect is kept here for the record of the old code.

**Acceptance tests.** Ingesting two overlapping synthetic chunks yields day files with no duplicate
rows; re-ingesting is a no-op; manifest counts match.

## D8 — Import-time CUDA side effects and CUDA-only code paths

**Evidence.** `deeplob_optimized.py` lines 12–17 call `torch.cuda.get_device_name(0)` and set cuDNN/TF32
flags at import, and `III_…py` lines 28–35 do the same. `IV_validation.py:43` guards its prints with
`torch.cuda.is_available()`; it fails only because it imports `deeplob_optimized`.
`torch.amp.autocast(device_type='cuda')`, `GradScaler` and `AdamW(fused=True)` are used throughout.
`cudf` is imported in the normalisation script and in `data_quality_check.ipynb`, and CuPy only in that
notebook (`I_lakeapi.ipynb` uses pandas).

Verified on CPU:
- `deeplob_optimized` raises `AssertionError: Torch not compiled with CUDA enabled` at import, so
  every training and evaluation module fails too.
- `gpu_loaders`, `trading_strategy`, `V_…` and `model_sentiment_visualization` import fine.
- With the CUDA calls patched out, the loader's `float16` batches still fail in the model on CPU
  (`RuntimeError: Input type (c10::Half) and bias type (float)`).

**Required behaviour.** No side effects at import. Device from `hft.device.get_device()`. Plain
float32 training without AMP. Polars instead of cuDF/pandas.

**Acceptance tests.**
- `python -c "import hft, hft.models.deeplob, hft.train, hft.eval"` succeeds and prints nothing.
- A test greps `src/` for `cuda`, `cudf`, `cupy`, `autocast`, `GradScaler`, `float16` and expects none.
- DeepLOB forward pass on `cpu` with a batch shaped from the smoke config returns `[batch, 3]`.

## D9 — Duplicated and dead code, hard-coded paths

**Evidence.**
- `single_model_parallelism.py` has the same logic as `III_single_model_parallelism.py` (AST diff).
  The differing lines are comments, plus two code differences. First, `III_` imports `gpu_dataset`,
  which was renamed to `gpu_loaders` in `ffe9ae1`, so `III_` raises `ModuleNotFoundError`. Second,
  `single_…` imports correctly but has no `__main__` guard, so running it does nothing.
- `obsolete/` and a nested directory named like the repo.
- The default paths disagree. `deeplob_optimized.py:23,89` and `IV_validation.py:154,203,595,654`
  assume the working directory is the parent of the repo. `II_…:39-42`, `IV_validation.py:502` and
  the notebooks assume the repo root. No single working directory satisfies all of them.

**Required behaviour.**
- Delete the duplicate trainer and the nested directory; git keeps them. Done in phase 0.
- `obsolete/` is kept as `legacy/` by the user's decision. It is reference code only and is never
  imported.
- One implementation per concern; all paths from config.

**Acceptance test.** A test asserts no string literal in `src/` contains the repo directory name,
`data_normalized` or `data_raw`.

## D10 — No config, no seeds, no tests; docs and code disagree

**Evidence.** Hyper-parameters are literals in `main()`; no `seed`/`manual_seed` call anywhere; no
test files. README and code disagree on `split_batches` and the Inception ratios; the LSTM has
`dropout=0.1` with a single layer, which has no effect; shape comments in `DeepLOB.forward` are wrong.

**Required behaviour.** Pydantic config + YAML, `set_seed`, tests per `.claude/rules/testing.md`. Where README and
code disagree, the code is what actually ran: move the code's value to config and note the
discrepancy in the commit message.

**DECISION.** Whether the LSTM should get real dropout (for example on its output) or none. Ask.

**Acceptance tests.** Two smoke runs with the same config and seed on `cpu` give identical val
metrics; changing the seed changes them.

## D11 — Artefacts in git; plots embed every tick

**Evidence.** `results/` is about 65 MB of HTML (one file is 41 MB) and `models/` holds checkpoints,
all tracked. The plot functions pass full-resolution series to `go.Scatter`.

**Required behaviour.** Artefacts in run directories under the data root, ignored by git. Downsampled
plots (`implementation-plan.md` phase 9).

**Acceptance tests.** A figure built from a large synthetic series stays within the configured point limit per
trace; a test asserts no tracked file exceeds 1 MB.

## D12 — Documentation describes a WSL/RAPIDS setup

**Evidence.** `README/env_setup.md` describes WSL 2, RAPIDS 25.06, Python 3.13 and CUDA 12.9. The saved
notebook output shows that the results were produced in `rapids-25.02` with Python 3.10.
`requirements.txt` pins `numpy==2.3.0`, which does not support Python 3.10. The environment that
produced the results is recorded nowhere.

**Required behaviour.**
- Phase 0 replaces the root README with a short one: what this is, that the published metrics are
  invalid, and where the docs are.
- Phase 1 adds setup (`uv sync`), the data location and the smoke run.
- Phase 10 writes the full docs.
- Do not copy the old reported metrics into new docs.

## D13 — Validation round-trips through a temp parquet and couples to the training loader

**Evidence.** `IV_validation.py` lines 202–233 concatenate the period with pandas, write a temporary
parquet, and re-read it through `create_gpu_data_loaders(valid_frac=1.0)`; predictions are then
aligned to prices by truncating arrays to equal length (line 294) and by a time merge. That alignment
is not merely fragile but wrong; see D14. `stride=1` is hard-coded (line 224) while the `stride`
parameter is accepted and ignored.

**Required behaviour.** `hft eval` gets a `WindowDataset` from the loader; predictions carry their own
timestamps (`Predictions.ts`) and are joined to prices by timestamp, never by position.

**Acceptance tests.** Prediction count equals dataset length; every prediction timestamp exists in the
source day file; shuffling batch order does not change the saved output.

## D14 — Predictions are permuted in time and stamped one window early

**Evidence.** `discovery-report.md` N1.
- `IV_validation.py:216` takes the *validation* loader of `create_gpu_data_loaders(valid_frac=1.0)`,
  which samples through `SubsetRandomSampler` (`gpu_loaders.py:255-261`).
- Predictions are collected in that random order (`IV_validation.py:258-271`) and stamped with
  `received_time[:N]` (`:293`). Prediction `k` belongs to a random sample but gets row `k`'s
  timestamp.
- The same code was in place at `3993af9`, the commit that added the reported validation run.
- The saved notebook output agrees: the hourly prediction mix is 46.3–46.9 % DOWN in every hour, the
  binomial noise of a random permutation.
- Even in order, prediction `k` would be stamped with row `k`, 99 rows (~15 s) before the end of its
  input window. That is look-ahead in the backtest.

**Impact.** Every trading number in the old README and notebook is unrelated to the model.

**Required behaviour.**
- The dataset returns the decision timestamp (the `ts` of the window's last grid point) with each
  sample.
- `Predictions` requires `ts`.
- Evaluation iterates val and test sequentially.
- Nothing is aligned by position.

**Acceptance tests (phase 7, in `tests/`).**
- Each saved prediction's `ts` equals the timestamp of the last row of its input window.
- Saved predictions are identical under two different train-shuffle seeds for the same model weights,
  and under shuffled batch order.
- Prediction count equals dataset length; every `ts` exists in the source day.

## D15 — float16 storage makes raw prices infinite

**Evidence.** `gpu_loaders.py:120-121` casts features and mid to `float16`. Verified: `65519 → 65504`,
`70000 → inf`, `95000 → inf`. Today the loader sees z-scores, so the damage is a ~1e-3 resolution
loss. Moving the labels to raw mid (D2) inside this loader would turn every 2025 BTC price into `inf`.

**Required behaviour.** Feature cache in float32, raw mid in float64. No `float16` anywhere in `src/`.

**Acceptance tests.**
- A label computed at a price of 90,000 is finite and correct.
- The mid used for labels is exact: twice the mid as int64 half-ticks from the cached level-0 ticks
  (ADR 0003 C7); the return comparison runs in float64.
- The hygiene grep finds no `float16`.

## D16 — Evaluation parameters are not bound to the trained model

**Evidence.** `IV_validation.py` asks the caller to supply `window`, `horizon`, `alpha` and `depth`
again by hand, and hard-codes `stride=1` (line 224). The checkpoint stores none of them. A model can
be scored against labels it was not trained on, without any warning.

**Required behaviour.** A saved model carries its `DataSpec` and the effective label configuration of
its training run. Evaluation reads them and raises on any mismatch with the evaluation config.

**Acceptance tests.** Evaluating with a horizon or threshold different from the training run raises.
Saving and loading a model round-trips its `DataSpec`.

## D17 — Failures are swallowed and output looks complete

**Evidence.**
- An unreadable file is skipped and its neighbours are glued together (`gpu_loaders.py:100-102`).
- Exceptions while attaching timestamps and prices are printed and swallowed
  (`IV_validation.py:319-323`), after which the predictions file is silently not written.
- `warnings.filterwarnings('ignore')` runs at import of `trading_strategy.py:12` and hides warnings
  for the whole process.
- `raw_price` silently falls back to zeros when no raw file matches (`IV_validation.py:311`).

**Required behaviour.**
- A failing stage is marked failed in the manifest and writes no output (`.claude/rules/reproducibility.md`).
- No bare `except` that continues.
- No global warning filters.
- No placeholder values standing in for missing data.

**Acceptance tests.**
- A corrupt input day makes its stage fail with no output directory.
- The hygiene test finds no `filterwarnings("ignore")` and no `except …: pass` in `src/`.

## D18 — Feature column layout is implicit

**Evidence.** `gpu_loaders.py:84-94` feeds all bid levels and then all ask levels, each as
(price, size). The first 1 × 2 stride-2 convolution therefore pairs price with size. The second pairs
adjacent levels on the **same side**, not bid with ask at the same level. `README/model_architecture.md:7`
says "adjacent bid/ask levels". The original DeepLOB layout is `[ask_p, ask_v, bid_p, bid_v]` per
level.

**Required behaviour.** The layout is fixed by decision 8 (per level `[ask_p, ask_s, bid_p, bid_s]`)
in `represent.level_block`. The feature writer asserts it and records it in `meta.json`.

**Acceptance test.** The column order in a built feature cache equals the decision-8 layout recorded
in `meta.json`. A model refuses a cache with a different layout.

## D19 — DeepLOB differs from the paper: no temporal convolutions

**Evidence.** Checked on 2026-12-08 against the paper (Zhang, Zohren and Roberts 2019, §IV.B,
Figs. 3–4). `deeplob_optimized.py:186–196` has three spatial convolutions (1×2, 1×2, 1×10) with
32 filters and no temporal convolution. The paper follows each of them with two 4×1@16 convolutions
with zero padding, 16 filters in total per layer. The code's Inception is a four-branch module
totalling 32 channels (`:112–155`, ratios 0.2/0.4/0.3/0.1); the paper's has three branches of 32
filters each (1×1→3×1, 1×1→5×1, max-pool→1×1). Before its Inception and LSTM, the old model
therefore saw each time step's book on its own and mixed time only inside the Inception.

**Required behaviour.** Decision 25 (ADR 0002 A15): the six 4×1 temporal convolutions are restored
with length-preserving zero padding. Filter counts (16) and the three-branch Inception@32 follow the paper too (decision 25a).

**Acceptance tests.** The layer list and parameter count match ADR 0002 A15. A forward pass keeps
the time length at every stage. Changing input step `j` changes the convolution output only within
the receptive field of the six stacked, padded 4×1 kernels, as computed from the padding, and never
outside the window.

## D20 — The backtest's signal set would depend on label existence (look-ahead by selection)

**Evidence.** Found by the phase-5 validity review (2026-12-13), not in the original code. A valid
decision point of `WindowDataset` requires `y[j] ≠ −1`, that is, the next horizon (10 minutes)
stays in the same block and the same UTC day. Whether a gap, a Bybit restart or a resync comes in
the next 10 minutes is not known at `ts[j]`. For classification metrics this only defines the
labelled population (no outcome is used to select it), which is acceptable and is stated in the
reports. A backtest that trades only on these points, however, never opens a position in the 10
minutes before a gap or a segment change: selection on future information in the P&L.
`evaluation-protocol.md` said the backtest uses the same set "as a live system would".

**Required behaviour.** The backtest's signal points depend on the window only: `block[j] ≥ 0` and
the window `j−W+1 … j` in one continuous run of one block, without the label condition. Metric
reports state the labelled population (every labelled decision point).

**Acceptance test (phase 8).** A point whose horizon contains a segment change, but whose window
does not, still produces a signal in the backtest.

## D21 — The horizon report's ranking ignores P(FLAT)

**Evidence.** New code, not in the original. `hft.eval.horizon_report._lean` scores DeepLOB and the
logistic regression by `log P(UP) / P(DOWN)`. A point with P(UP) 2 % and P(DOWN) 1 % gets a higher
score than one with 45 % and 25 %, although it almost certainly stays FLAT. The score feeds "the
strongest 1 %" and the relative clusters, which therefore pick quiet moments for these two scorers and
understate what they earn (ADR 0007 E). The direction AUC is not affected in the same way: it is
computed on the moves only, where P(FLAT) plays no part. The absolute clusters
(`hft.eval.clusters`) already use `P(UP) − P(DOWN)`.

**Required behaviour.** The strongest share and the relative clusters rank a probabilistic scorer by
`P(UP) − P(DOWN)`.

**Acceptance test.** Of two points with probabilities (DOWN, FLAT, UP) of (0.01, 0.97, 0.02) and
(0.25, 0.30, 0.45), the second ranks as the stronger UP signal.
