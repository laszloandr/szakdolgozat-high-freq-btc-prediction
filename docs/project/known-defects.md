# Known defects in the existing code

Each entry says what is wrong, what the new code must do, and how to prove it. Line numbers refer to
the files at commit `490027e` (`git show 490027e:<path>`). Verify the evidence yourself before acting on an entry; if
the code does not match the description, stop and tell the user.

## Status

| ID | Title | Severity | Phase | Status |
|---|---|---|---|---|
| D1 | Normalisation looks ahead | critical | 3 | open |
| D2 | Labels computed from z-scored prices | critical | 4 | open |
| D3 | Windows and horizons ignore gaps and irregular sampling | high | 2, 5 | open |
| D4 | No embargo; validation doubles as test | high | 5 | open |
| D5 | Label threshold was only ever applied to z-scores | high | 4 | open |
| D6 | Backtest ignores costs, spread, latency | high | 8 | open |
| D7 | Raw files overlap; `origin_time` unreliable | medium | 1 | open |
| D8 | Import-time CUDA side effects and CUDA-only code paths | blocker on macOS | 6 | open |
| D9 | Duplicated and dead code, hard-coded paths | medium | 0 | open |
| D10 | No config, no seeds, no tests; docs and code disagree | medium | 6, 7 | open |
| D11 | Artefacts in git; plots embed every tick | medium | 0, 9 | open |
| D12 | Documentation describes a WSL/RAPIDS setup | low | 0, 11 | open |
| D13 | Validation round-trips through a temp parquet and couples to the training loader | medium | 8 | open |

Update the Status column (`open` → `in progress` → `done (<commit>)`) at the end of each phase.

---

## D1 — Normalisation looks ahead

**Evidence.** `II_preprocessing_normalize_data.py`, `process_parquet_files`: line 319 calls
`update_rolling_stats` with the *current* file, and line 330 normalises that same file with the
resulting statistics. Each file covers about 15 days and only the last `window_days` (5) days are
kept, so the first days of a file are scaled with the mean and std of days that come after them.

**Required behaviour.** Statistics for day `D` use days strictly before `D` (`/data-contract`,
"Causal normalisation"). Granularity is the day, not the file. Warm-up days produce no features.

**Acceptance tests (`tests/invariants/test_normalisation_causal.py`).**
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

**Required behaviour.** Labels from raw Float64 mid with a time horizon, per `/eval-protocol`; horizon
and threshold from config.
Normalised arrays are never passed to label code; enforce it by type or by function signature.

**Acceptance tests (`tests/invariants/test_labels.py`).**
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

**Required behaviour.** Gap mask from `hft.data.gaps`; windows and horizons spanning a gap are
invalid; horizon expressed as a duration. See `/data-contract`.

**Acceptance tests.**
- Synthetic day with a 30 s hole: no dataset sample has a window or horizon covering the hole.
- Every returned window has strictly increasing timestamps and no step above the configured gap
  threshold.
- Dataset length equals the count computed independently from the mask.

## D4 — No embargo; validation doubles as test

**Evidence.** `gpu_loaders.create_gpu_data_loaders` line 237 splits by fraction of the sample index;
adjacent train and validation samples share window and horizon rows. The trainer selects the best
checkpoint on that validation set (`III_…py` lines 399–419) and the README reports the same numbers as
the test result.

**Required behaviour.** Date-based splits and embargo read from config and validated, test split
guarded (`/eval-protocol`). Model selection on val only.

**Acceptance tests.**
- No timestamp used by any train sample (window or horizon) is within the embargo or later.
- `loader.days(Split.TEST)` and `loader.windows(Split.TEST, …)` raise without `allow_test=True`.
- A grep-style test asserts `allow_test=True` appears only in the `eval --final` code path.

## D5 — Label threshold was only ever applied to z-scores

Consequence of D2. The threshold in the code was never applied to real returns, so its value carries
no information about a sensible class balance on raw prices; applied unchanged to raw returns it may
put nearly every sample in one class.

**Required behaviour.** Move the value to config unchanged (refactor rule 5). After D2 is fixed,
produce the evidence described in `/eval-protocol` ("Label") on the train split and present it. The
user sets the value. Do not start training runs meant as results before that.

**Acceptance.** A short report in the run directory of the labels stage: distribution of `|r|` at the
configured horizon, class balance for a range of candidate thresholds, median spread in the same
units — all from train days only (assert no val/test day is read).

## D6 — Backtest ignores costs, spread and latency

**Evidence.** `trading_strategy.py`: entries and exits both use `raw_price` (lines 146–181), which
`IV_validation.py` line 170 fills with `ask_0_price`; no fee term anywhere; a signal trades on the
same row that produced it; open positions are closed at "the first price of the next day"
(lines 101–108) although the market has no sessions; Sharpe is annualised with `sqrt(252)` (line 238).

**Required behaviour.** Backtest rules from `/eval-protocol`; fee, latency and sizing from config.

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

**Required behaviour.** Daily partitions, dedup on write, `received_time` as the only clock,
manifest counters for duplicates and epoch-zero `origin_time` (`/lob-download`).

**Acceptance tests.** Ingesting two overlapping synthetic chunks yields day files with no duplicate
rows; re-ingesting is a no-op; manifest counts match.

## D8 — Import-time CUDA side effects and CUDA-only code paths

**Evidence.** `deeplob_optimized.py` lines 12–17 call `torch.cuda.get_device_name(0)` and set cuDNN/TF32
flags at import; `III_…py` lines 28–35 and `IV_validation.py` lines 41–49 do the same.
`torch.amp.autocast(device_type='cuda')`, `GradScaler` and `AdamW(fused=True)` are used throughout.
`cudf` is imported in the normalisation script and both notebooks. Importing any of these modules on
macOS fails.

**Required behaviour.** No side effects at import. Device from `hft.device.get_device()`. Plain
float32 training without AMP. Polars instead of cuDF/pandas.

**Acceptance tests.**
- `python -c "import hft, hft.models.deeplob, hft.train, hft.eval"` succeeds and prints nothing.
- A test greps `src/` for `cuda`, `cudf`, `cupy`, `autocast`, `GradScaler`, `float16` and expects none.
- DeepLOB forward pass on `cpu` with a batch shaped from the smoke config returns `[batch, 3]`.

## D9 — Duplicated and dead code, hard-coded paths

**Evidence.** `single_model_parallelism.py` is an older copy of `III_single_model_parallelism.py`
(hundreds of differing lines); `obsolete/`; a nested directory named like the repo; default arguments
such as `"./szakdolgozat-high-freq-btc-prediction/data_normalized"` assume the script is launched from
the parent directory.

**Required behaviour.** Delete the duplicate trainer, `obsolete/` and the nested directory (git keeps
them). One implementation per concern; all paths from config.

**Acceptance test.** A test asserts no string literal in `src/` contains the repo directory name,
`data_normalized` or `data_raw`.

## D10 — No config, no seeds, no tests; docs and code disagree

**Evidence.** Hyper-parameters are literals in `main()`; no `seed`/`manual_seed` call anywhere; no
test files. README and code disagree on `split_batches` and the Inception ratios; the LSTM has
`dropout=0.1` with a single layer, which has no effect; shape comments in `DeepLOB.forward` are wrong.

**Required behaviour.** Pydantic config + YAML, `set_seed`, tests per `/add-model`. Where README and
code disagree, the code is what actually ran: move the code's value to config and note the
discrepancy in the commit message.

**DECISION.** Whether the LSTM should get real dropout (for example on its output) or none. Ask.

**Acceptance tests.** Two smoke runs with the same config and seed on `cpu` give identical val
metrics; changing the seed changes them.

## D11 — Artefacts in git; plots embed every tick

**Evidence.** `results/` is about 65 MB of HTML (one file is 41 MB) and `models/` holds checkpoints,
all tracked. The plot functions pass full-resolution series to `go.Scatter`.

**Required behaviour.** Artefacts in run directories under the data root, ignored by git. Downsampled
plots per `/viz`.

**Acceptance tests.** A figure built from a large synthetic series stays within the configured point limit per
trace; a test asserts no tracked file exceeds 1 MB.

## D12 — Documentation describes a WSL/RAPIDS setup

**Required behaviour.** Phase 0 replaces the root README with a short one (what this is, `uv sync`,
where the data lives, how to run the smoke config). Phase 11 writes the full docs. Do not copy the
old reported metrics into new docs.

## D13 — Validation round-trips through a temp parquet and couples to the training loader

**Evidence.** `IV_validation.py` lines 202–233 concatenate the period with pandas, write a temporary
parquet, and re-read it through `create_gpu_data_loaders(valid_frac=1.0)`; predictions are then
aligned to prices by truncating arrays to equal length (line 294) and by a time merge.

**Required behaviour.** `hft eval` gets a `WindowDataset` from the loader; predictions carry their own
timestamps (`Predictions.ts`) and are joined to prices by timestamp, never by position.

**Acceptance tests.** Prediction count equals dataset length; every prediction timestamp exists in the
source day file; shuffling batch order does not change the saved output.
