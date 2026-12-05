# Discovery report

Independent review of the repository at commit `490027e` (HEAD of `main`, 2026-12-04). No code was
changed. Line numbers refer to the files at that commit.

> **After phase 0:**
> - `models/` and `results/` were removed from git tracking and moved locally into `legacy/`.
> - `obsolete/` became `legacy/`.
> - `single_model_parallelism.py` was deleted.
> - Notebook outputs were stripped.
>
> Every path and notebook output cited below is still available at `490027e`
> (`git show 490027e:<path>`).

**How it was produced.**
- Code structure: the codebase-memory index (213 nodes, 60 call edges).
- Source and evidence: every live module read in full.
- Text sources: notebooks (code and saved outputs), README files, text reports under `results/` and
  `models/`, and git history (`git show <commit>:<file>`).
- Runtime checks: the repository's own functions, run on synthetic data in a throwaway CPU venv outside
  the repo (torch 2.15 CPU, pandas 3.1, Python 3.14). The script is not part of the repo. The results
  are quoted where used as evidence.

The data is not in the repository. Anything that depends on its content is stated as such in §5.

---

## 0. Summary, ranked by effect on the validity of results

| # | Finding | Effect |
|---|---|---|
| 1 | **Saved predictions are randomly permuted in time** before the trading simulation sees them (N1) | Every trading number (10.26 % return, Sharpe 7.43, +17.84 % vs buy-and-hold) is unrelated to the model. |
| 2 | **Labels are computed from z-scored prices.** The direction is inverted whenever the z-scored mid is negative, and the magnitude explodes near zero (H2, N2) | Classification metrics measure an artifact of the label construction, not price direction. |
| 3 | **Normalisation uses only the last 5 days of the file being normalised**, i.e. mostly future days (H1, N3) | Inputs *and* labels depend on future information. This includes the March "test" file. |
| 4 | Selected checkpoint is from **epoch 1**; nothing after it improved (N4) | Training did not converge to anything better than one pass. |
| 5 | **Neither training script runs** as committed. The code that produced the checkpoint is only runnable from an older commit (N5) | Not reproducible from HEAD. |
| 6 | Backtest: no fees, ask-only price, simple-sum return, 5-point Sharpe (H6, N16) | With 96,066 trades, any realistic fee dominates the result. |
| 7 | No time-based split, no embargo, no seeds, no config stored with any result (H4, H11) | Results cannot be traced to code, configuration and data. |

---

## 1. Inventory

Stages follow the logical stages in `.claude/rules/framework.md`.

| File | What it does | Stage | Reads | Writes | Status |
|---|---|---|---|---|---|
| `I_lakeapi.ipynb` | One `lakeapi.load_data(table="book")` call for a hard-coded range (2024-10-15 → 2024-10-31) | Ingestion | lakeapi (credentials from environment) | `data/book_btc_usdt_<start>_<end>.parquet` | Live, manual. One range per edit. |
| `data_quality_check.ipynb` | Time range, gap and missing-second stats; LOB feature stats; analysis of a predictions file | Quality validation + analysis | `./data`, `./data_normalized`, `results/deeplob/predictions_*.parquet` | printout, a PNG under `results/data_quality_analysis/` | Live, needs cuDF/CuPy. Only cells 4 and 6 have saved outputs. |
| `II_preprocessing_normalize_data.py` | Per-file z-score of all 20 levels using "rolling" day statistics | Transformation | `./data/book_*.parquet` (cuDF) | `./data_normalized/norm_book_*.parquet` (full copy, all columns) | Live. Needs cuDF. Look-ahead, see H1. |
| `deeplob_optimized.py` | `find_normalized_files` / `load_book_chunk` (file discovery); `InceptionModule`; `DeepLOB` | Data access + algorithm | directory listing | — | Live. Fails to import without CUDA. |
| `gpu_loaders.py` | `GPUCachedDataset`: loads files, concatenates, windows, labels; `create_gpu_data_loaders`: fractional split | Data access + transformation (labels) + data separation | normalised parquet | — | Live. Imports on CPU. |
| `III_single_model_parallelism.py` | Trainer (micro-batches, AMP, gradient accumulation, early stopping) and `main()` with literals | Algorithm execution | normalised files via the two modules above | `models/deeplob_single_parallel_f1_*.pt`, `models/classification_report_single_parallel.txt`, `./best_confusion_matrix_single_parallel.png` | **Broken.** Imports a module, `gpu_dataset`, that no longer exists (line 25). |
| `single_model_parallelism.py` | Same trainer, same logic, more comments | Algorithm execution | same | same | **Inert.** Imports `gpu_loaders` correctly but has no `if __name__ == "__main__"`, so running it does nothing. |
| `IV_validation.py` | Loads a checkpoint, evaluates it on a date range, writes report, confusion matrix and predictions parquet | Evaluation + result generation | normalised files, matching raw file, checkpoint | `temp/filtered_data_*.parquet` (deleted afterwards), `results/deeplob/validation_*`, `predictions_*.parquet` | Live, but the predictions file is mis-aligned (N1). |
| `trading_strategy.py` | `SimpleTradingStrategy`: consecutive-signal long/short, daily close, metrics | Evaluation (economic) | predictions parquet | — (in memory) | Live. |
| `V_trading_strategy_visualization.py` | Runs the strategy and writes a Plotly HTML with a trade table | Analysis/visualisation | predictions parquet | `results/visualizations/trading_strategy_*.html` | Live. |
| `model_sentiment_visualization.py` | Stacked prediction proportions per interval plus a price chart | Analysis/visualisation | predictions parquet | `results/visualizations/prediction_proportions_*.html` | **Broken against the current pipeline.** Requires column `ask_0_price`, which `IV_validation.py` does not write (N14). |
| `validation_and_strategy.ipynb` | Demo driver: downloads one raw and one normalised file from Google Drive, runs validation and the trading visualisation | Orchestration | Drive, files above | as above | Live, but its saved outputs do not match its code (N17). |
| `obsolete/model_sentiment_visualization.py` | Copy of the live script with English comments | — | — | — | Dead |
| `obsolete/btc.ipynb` | Early exploration | — | — | — | Dead |
| `szakdolgozat-high-freq-btc-prediction/results/analysis/*.png` | Stray output from a run started in the parent directory | — | — | — | Dead artifact |
| `models/*.pt` (6) | Checkpoints | Artifacts | — | — | `deeplob_single_parallel_f1_0.4369.pt` is used. `best_deeplob_.pt` is not loadable with the current architecture. The other three load but carry no metadata. |
| `results/deeplob/*`, `models/*.txt` | Classification reports and confusion matrices | Artifacts | — | — | Produced under the defects below. |
| `results/vamp_midprice_extreme-RL/*.html` | Output of an earlier model (commit `b07e7a4`) whose code is no longer in the repo | Artifacts | — | — | Orphaned |
| `results/visualizations/prediction_rolling_avg_predictions.html` (41 MB) | Rolling prediction average. No code in the repo writes this filename. | Artifact | — | — | Orphaned |
| `README.MD`, `README/*.md` | Thesis documentation | Docs | — | — | Partly contradicts the code, see H11 and H13 |
| `requirements.txt` | Pins torch 2.7.1, numpy 2.3.0, etc. | Environment | — | — | Not the environment that produced the results (N17) |

Call graph (from the index). The two training scripts and `IV_validation.validate_model` both call
`deeplob_optimized.load_book_chunk → find_normalized_files` and
`gpu_loaders.create_gpu_data_loaders → GPUCachedDataset`.
`V_trading_strategy_visualization.load_and_visualize_strategy` calls every public method of
`SimpleTradingStrategy`. There are no other cross-module calls. The notebooks drive `IV_validation`
and `V_…` and are not indexed.

---

## 2. Data flow, traced end to end

### 2.1 Pipeline
```
lakeapi ──I_lakeapi.ipynb──▶ data/book_btc_usdt_<s>_<e>.parquet        (~15-day chunks, boundary dates shared)
   │
   └─II_preprocessing──▶ data_normalized/norm_book_…parquet            (all 80 price/size cols z-scored, per file)
                              │
     deeplob_optimized.find_normalized_files (filename date overlap only)
                              │
     gpu_loaders.GPUCachedDataset: read 40 cols (10 levels), concat all files, float16
                              │  windows by row index, label from normalised mid
     create_gpu_data_loaders: first 90 % of sample indices = train, last 10 % = val
                              │
     III/single trainer ──▶ models/deeplob_single_parallel_f1_0.4369.pt (epoch 1)
                              │
     IV_validation: same loader on one temp file, valid_frac=1.0, stride=1
                              │  predictions in sampler order; timestamps = first N rows
                              ▼
     results/deeplob/predictions_…parquet {received_time, prediction, normalized_price, raw_price=ask_0}
                              │
     trading_strategy / V_… ──▶ trades, metrics, HTML
```

### 2.2 One training sample
1. **Rows.** `GPUCachedDataset._load_all_files_to_gpu` reads `bid_j_price, bid_j_size` (j = 0..9) and
   then the same for ask (`gpu_loaders.py:84-94`). It does not read `received_time`. The column order
   fed to the model is `bid_0_p, bid_0_s, bid_1_p, …, bid_9_s, ask_0_p, …, ask_9_s`. This was verified:
   `ask_0_price` sits at index 20.
2. **Normalisation.** Already applied on disk. The values are `(x − μ)/σ`, where μ and σ come from the
   **last 5 calendar days present in the same file**. For a 15-day file these are days 11–15 of that
   file (H1, N3).
3. **Precision.** Features and mid are cast to `float16` (`:120-121`). The resolution near |z| = 1 is
   0.00098.
4. **Concatenation.** All files are concatenated into one tensor (`:140-141`). This crosses file
   boundaries, where the normalisation statistics change and boundary days may be duplicated.
5. **Window.** Sample `i` starts at row `s = 5·i` (stride 5). The input is rows `[s, s+100)`, reshaped
   to `(100, 40)` (`:165-168, 185`).
6. **Label.** `r = (mid[s+199] − mid[s+99]) / mid[s+99]` with `mid = (bid_0_z + ask_0_z)/2`, a mix of
   two different z-scores. `y = 2` if `r > 0.002`, `0` if `r < −0.002`, else `1` (`:188-189`).
7. **Split.** Sample indices `[0, 0.9·n)` are train and the rest are val, both drawn through
   `SubsetRandomSampler` (`:236-261`). The last train sample's label row and the first val sample's
   window share 195 rows. There is no gap between them.
8. **Training.** The loader returns batches of 256 (`64 × split_batches=4`). Each batch is split into 4
   sequential micro-batches under CUDA autocast. Each loss is divided by 4. Gradients accumulate over 4
   loader batches, so one optimizer step covers 1,024 samples (`III…py:100, 139-169, 190-213`).
9. **Selection.** After each epoch the model is scored on val with "directional F1" (mean of the
   Up and Down F1). A checkpoint is saved on improvement, and training stops after 5 epochs without
   one (`:399-468`). The saved model has `epoch: 1` in its metadata.

### 2.3 One evaluation and trading sample
1. **Files.** `validate_model("2025-03-05", "2025-03-10")` finds
   `norm_…_20250301_20250305` and `norm_…_20250305_20250310`. It clips each file's range to the
   request, so the first file becomes `[03-05 00:00, 03-05 00:00]` (notebook output).
2. **Raw prices.** Both normalised frames are filtered by `received_time`. The matching raw file is
   looked up by a name built from the **clipped** dates (`IV_validation.py:153-156`), and only
   `ask_0_price` is kept (`:170`).
3. **Loader.** The normalised frames are concatenated, written to a temp parquet and re-read through
   `create_gpu_data_loaders(valid_frac=1.0, stride=1)` (`:203-226`). That gives
   `N_rows − 200 = 2,784,801` samples, drawn by `SubsetRandomSampler`, i.e. in random order (verified).
4. **Prediction and label.** Prediction `k` in sampler order is computed from rows `[π(k), π(k)+100)`
   and scored against the label at row `π(k)+199`. The metrics are order-invariant, so the confusion
   matrix in the report is internally consistent.
5. **Timestamps.** `metrics['timestamps'] = combined_data['received_time'][:N]` (`:293`). Row `k`'s
   timestamp is attached to prediction `k`, which is the prediction for the random sample `π(k)`.
   `raw_price` is then merged on that timestamp (`:300-306`).
6. **Trading.** `trading_strategy` maps {0, 1, 2} to {−1, 0, +1}. It counts consecutive identical
   signals row by row and enters or exits at the **same row's** `raw_price`, which is the best ask
   (`:130-177`). It closes at the **last row of each calendar day** (`:180-192`). Profit is
   `exit/entry − 1`, and the total is a simple sum (`:233`).

---

## 3. Verdicts on H1–H13

| H | Verdict | Evidence | Corrected wording |
|---|---|---|---|
| **H1** | **Confirmed, and worse than stated** | `II_preprocessing_normalize_data.py:319` updates the stats with the current file and `:330` normalises that same file. `update_rolling_stats` appends every day of the file (`:170-183`) and then keeps the last `window_days` entries (`:186-192`). Synthetic check: for two consecutive 16-day files the statistics used were `2025-01-12…01-16` and `01-26…01-30`, i.e. only the tail of the file itself. | "Each file is normalised with the statistics of **its own last 5 days**. Earlier files never contribute (files are ≥ 5 days long), so the first ~10 days of every 15-day file are scaled with future data. The March test file is normalised with March's own statistics. The `--stats_update_freq` argument is parsed (`:45`, `:301`) and never used." |
| **H2** | **Confirmed, with a sharper consequence** | `gpu_loaders.py:117` computes the mid from normalised `bid_0_price`/`ask_0_price`. `deeplob_optimized.py:40` selects `norm_book_*` files. `:188` computes the relative change. The notebook output shows normalised `bid_0_price ≈ −1.44`. Synthetic check: the same +0.05 rise is labelled **Up (2)** at a level of +1 and **Down (0)** at a level of −1. | "The label is the relative change of an average of two differently scaled z-scores. Its sign is **inverted whenever the normalised mid is negative**, which happens whenever the price is below the file's last-5-day mean. Its magnitude diverges as the normalised mid approaches 0, so the 'stable' class is mostly decided by how far the price is from that mean. That distance is visible in the model's input." |
| **H3** | **Confirmed** | No time column is read (`gpu_loaders.py:84-94`). One concatenated tensor (`:140`), indices by row (`:157-168`). Measured spacing in the March predictions file: mean 0.155 s, min 0.041 s, max 6.17 s. Largest gap in Oct data: 10.28 s; 205 missing whole seconds in 16 days (notebook outputs). | Add: "At file boundaries the normalisation statistics change abruptly, so a window or label crossing a boundary compares values on different scales. Overlapping boundary days (H7) can make time run backwards inside one window." |
| **H4** | **Partly correct** | The split is a fraction of the sample index with no gap: 195 rows shared at the boundary with the defaults (synthetic check). Val drives early stopping and checkpoint selection (`III…py:399-419`). README.MD:16 and :39 call it the "test". **However**, a separate out-of-sample evaluation exists: training covers 2024-11-01 → 2025-02-28 (`III…py:482-485`) and `IV_validation` evaluates 2025-03-05 → 03-10. | "Val (last 10 % of samples, ≈ 17–28 Feb) is used for selection and is presented in the README as the 'test' result. A separate March evaluation exists, but it is not clean: its file is normalised with its own future statistics (H1), its labels have the H2 artifact, and the trading rule was only ever looked at on that period. The boundary overlap without embargo is real, but it is tiny next to the other leaks." |
| **H5** | **Confirmed** | Follows from H2. Flat share: **51.2 %** in val (`models/classification_report_single_parallel.txt`) against **18.6 %** in March (`results/deeplob/validation_report_…txt`), with the same α. | Unchanged. Add: "Whether 0.2 % is a sensible threshold on real returns over ~15 s is unknown. A rough estimate (an assumption, not a measurement) is that it is many standard deviations of a 15-s BTC return, so nearly all samples would be flat. Measure it on the train split before choosing a value." |
| **H6** | **Partly correct** | No fee term anywhere in `trading_strategy.py`. The price is `raw_price` = `ask_0_price` (`IV_validation.py:170`) on both sides. Entry and exit use the same row (`:146, :152, :167`). Sharpe uses `sqrt(252)` (`:238`). **But** positions are closed at the **last row of the same day** (`:180-192`). The "close at first price of next day" block (`:105-123`) is unreachable, because every day already ends flat. | "No fees; best ask used as the only price, for longs and shorts alike (no spread). Signal and fill are on the same row, and that row is mis-attributed anyway (N1). Positions are force-closed at the last snapshot of each calendar day, an artificial session in a 24/7 market. Sharpe is `sqrt(252)` × the mean/std of **five** daily sums. 'Total return' is a simple sum of trade returns, compared with a compounded buy-and-hold." |
| **H7** | **Confirmed for naming and for `origin_time`; extent of overlap not verifiable** | Raw and normalised files share boundary dates (`…_20241101_20241115`, `…_20241115_20241130`, `…_20250301_20250305`, `…_20250305_20250310`; `validation_and_strategy.ipynb` cell 0). In `data_quality_check.ipynb` cell 4, the earlier file `…_20241001_20241015` contains rows on 15 Oct, and `origin_time` starts at `1970-01-01`. | "Boundary dates appear in two files, and at least the first seconds of the boundary day are in the earlier file. How much is duplicated needs the data. `origin_time` contains epoch-zero values, and in the sample it lags `received_time` by up to ~2 s." |
| **H8** | **Confirmed, but the material problem is different** | Temp-file round trip at `IV_validation.py:203-226`; timestamps by position at `:293-294`. | "The positional alignment is not just fragile, it is wrong in two ways: (a) the loader yields samples in **random order**, and (b) even in order, prediction `k` would be stamped with the time of row `k`, which is 99 rows before the end of its input window. See N1." |
| **H9** | **Partly correct** | Verified on CPU: `import deeplob_optimized` raises `AssertionError: Torch not compiled with CUDA enabled` (lines 12–13). `II_…` fails on `import cudf`. `III`, `single_…` and `IV` import `deeplob_optimized`, so they fail too. **`gpu_loaders`, `trading_strategy`, `V_…` and `model_sentiment_visualization` import fine.** `IV_validation.py:43` guards its own CUDA prints. CuPy is used only in `data_quality_check.ipynb`, and cuDF only there and in `II`. `I_lakeapi.ipynb` uses pandas. Beyond imports: with the CUDA calls patched out, the loader's `float16` batches fail in the model on CPU (`RuntimeError: Input type (c10::Half) and bias type (float)`). | "Every module on the training and evaluation path fails on a machine without CUDA: `deeplob_optimized` at import, and the loader's float16 output at the first forward pass. Normalisation needs cuDF. Strategy, plotting and loader modules import." |
| **H10** | **Confirmed, but the two copies are described backwards** | AST diff: `III_…` and `single_…` are **logically identical**. The only code differences are (1) `III` imports `gpu_dataset` (renamed to `gpu_loaders` in `ffe9ae1`), so it raises `ModuleNotFoundError`; (2) `single_…` lacks the `__main__` guard. Everything else is comments. The default paths are inconsistent with each other: `deeplob_optimized.py:23,89` and `IV_validation.py:154,203,595,654` assume the working directory is the **parent** of the repo, while `II_…:39-42`, `IV_validation.py:502` and the notebooks assume the **repo root**. | "Two copies of the same trainer, neither runnable as committed. The 'numbered' one (`III`) is the broken one. No single working directory satisfies all default paths." |
| **H11** | **Confirmed, with more discrepancies** | No `seed`/`manual_seed` in any `.py` (grep). No tests. `split_batches`: README 3, signature default 3, `main` passes 4 (`III…py:54, 512`). Inception ratios: README 0.25/0.375/0.25/0.125 → 8/12/8/4 channels; code `(0.2, 0.4, 0.3, 0.1)` → **6/13/10/3** (verified). LSTM `dropout=0.1` with one layer has no effect (PyTorch warning, also in the notebook output). | Add: "README 'effective batch 192' is wrong: it is 1,024 per optimizer step. Micro-batches run sequentially, not in parallel. README says 'three 1 × 2 convolutions'; the third is 1 × 10. README 'P&L on raw mid-price' is wrong: it is the best ask. Shape comments in `DeepLOB.forward` (`:212, :215`) are wrong." |
| **H12** | **Confirmed** | `git ls-files` total is 67 MB, of which `results/` + `models/` are 66 MB. `.gitignore` covers neither, nor `data/` (the download location). Every tick is passed to `go.Scatter` (`V_…:93-103, 181-230`; `model_sentiment…:100-109`). | Refine: "`V_…` references plotly.js from a CDN (`:403`), so its size comes from data points. `model_sentiment…` uses default `write_html`, which also inlines the library. The 41 MB file has both, and no code in the repo produces it." |
| **H13** | **Confirmed** | `README/env_setup.md`: WSL 2, RAPIDS 25.06, Python 3.13, CUDA 12.9. The notebook's saved output shows the results were produced in `rapids-25.02` with **Python 3.10** on Linux (`validation_and_strategy.ipynb` cell 4). `requirements.txt` pins `numpy==2.3.0`, which does not support Python 3.10. `docs/project/local-pipeline-requirements.md` targets Apple Silicon. README results are the defective numbers. | Add: "Neither the documented environment nor `requirements.txt` is the one that produced the results. That environment is not recorded anywhere." |

---

## 4. New findings

Ranked by effect on validity. Each has evidence, impact and a way to verify a fix.

### N1 — Predictions are shuffled in time and offset by a window before trading (critical)
- **Evidence.**
  - `IV_validation.py:216` takes the *validation* loader of `create_gpu_data_loaders(valid_frac=1.0)`,
    which samples with `SubsetRandomSampler` (`gpu_loaders.py:255-261`). Synthetic check: the first
    indices yielded were `[7918, 62, 4138, …]`.
  - The predictions are collected in that order (`IV_validation.py:258-271`) and stamped with
    `received_time[:N]` (`:293`).
  - The same sampler and the same stamping were in place at `3993af9`, the commit that added the
    reported validation run (`git show 3993af9:gpu_dataset.py`, `:validation.py:251`).
  - The saved output agrees: in `data_quality_check.ipynb` cell 6, the hourly prediction mix is
    **46.3–46.9 % Down, 11.4–11.8 % Stable, 41.6–42.1 % Up in every hour shown**. That is the binomial
    noise of a random permutation (~115k rows/hour). A model reading a book that moved from 80k to 93k
    would not produce it.
  - Separately, even sequential predictions would be stamped 99 rows (~15 s) before the end of their
    input window: look-ahead in the backtest.
- **Impact.** The trading results in the notebook and README cannot be attributed to the model at all.
  They are a function of the marginal prediction mix and chance.
- **How to verify a fix.**
  - A test that writes predictions twice with different sampler seeds and asserts identical files.
  - A test that each prediction's timestamp equals the `received_time` of the last row of its input
    window.
  - For the old number: run the strategy on many random permutations of the prediction column (a null
    distribution) and see where 10.26 % falls.

### N2 — Label sign inversion and label/input coupling (critical)
- **Evidence.** Synthetic check in §3 H2: same price move, opposite label depending on the sign of
  the normalised level. The normalised level is also an input feature.
- **Impact.**
  - "Up/Down" means "away from / toward the file's future 5-day mean", depending on the side.
  - "Stable" is largely decided by |z|, which the model can read from its input.
  - The reported F1 values (0.437 val, 0.518 March) measure that coupling. The shift in class mix
    between periods (H5) and a test F1 above the val F1 are both consistent with it.
- **How to verify a fix.** Labels from raw float64 mid. A test that labels are identical under two
  different normalisations of the same raw data. A test that the same price path gives the same
  label at opposite price levels.

### N3 — Normalisation statistics come only from the tail of the file itself (critical)
- **Evidence.** §3 H1, synthetic check.
- **Impact.**
  - Every feature value encodes where the price is relative to its average over the *following* days
    of the same file, which is look-ahead in the inputs.
  - Through N2 the labels depend on the same future statistics.
  - The March test file is self-normalised.
- **How to verify a fix.** The perturbation test already described in `known-defects.md` (D1).

### N4 — The selected checkpoint is from epoch 1 (high)
- **Evidence.** `models/deeplob_single_parallel_f1_0.4369.pt` metadata `{'epoch': 1, 'directional_f1':
  0.4369…}`. `models/classification_report_single_parallel.txt` says "Epoch: 1". With patience 5,
  training stopped at epoch 6 with no improvement.
- **Impact.** The reported model is effectively one pass over the data. Later epochs got worse on val,
  consistent with fitting the label artifact or with an unsuitable optimizer setup (N8).
- **How to verify.** Record per-epoch train/val metrics in the run record, not just the best one.

### N5 — The code that produced the checkpoint cannot be run from HEAD (high)
- **Evidence.** `III…py:25` imports the missing module `gpu_dataset`, and `single_…py` never calls
  `main()` (verified). The checkpoint was committed in `5741a9f`, whose `single_model_parallelism.py`
  imported `gpu_dataset`, which existed there. Its literals (dates, stride, α, `split_batches=4`) match
  HEAD. The checkpoint stores no configuration, data range or code version.
- **Impact.** Reproducing the model requires checking out `5741a9f` and the same data, and in practice
  a CUDA machine with RAPIDS 25.02 and Python 3.10.
- **How to verify a fix.** Run record with git sha, effective config and input references; a CPU smoke
  run from HEAD.

### N6 — float16 storage (high, a trap for any fix)
- **Evidence.** `gpu_loaders.py:120-121`. Verified: `65519 → 65504`, `70000 → inf`, `95000 → inf`.
- **Impact.** Today the precision loss is about 1e-3 on z-scores. If labels are switched to raw mid
  inside this loader without removing float16, every price above 65,504 becomes `inf`. That covers all
  of 2025's BTC prices (80k–93k in the March file).
- **How to verify a fix.** A test that the loader keeps raw mid as float64 and the label for a price of
  90,000 is finite and correct.

### N7 — Stale classification report on improvement (medium)
- **Evidence.** `report_str` is assigned only when `ep % 10 == 0 or ep == 1` (`III…py:389-396`). It is
  written whenever F1 improves (`:441`). An improvement at epochs 2–9 would write epoch 1's report
  under the new epoch's header. This was harmless for the reported model only because it is epoch 1.
- **How to verify a fix.** Unit test: an improvement at epoch 3 writes epoch 3's report.

### N8 — Gradient accumulation and loss bookkeeping (medium)
- **Evidence.** `accum_steps = 4` with loss not divided by 4 (`III…py:190-213`), so the step uses the
  sum of 4 batch means. Gradients left over when `len(train_loader) % 4 ≠ 0` carry into the next
  epoch. The reported train loss is `Σ(loss·4)/n_samples` (`:215, :239`), which is not on the
  cross-entropy scale.
- **Impact.** The effective learning rate and batch size differ from the README. Train/val loss
  comparisons in the logs are meaningless.
- **How to verify a fix.** A test that one optimizer step equals the gradient of the mean loss over
  the effective batch.

### N9 — Evaluation parameters are not tied to the model (medium)
- **Evidence.** `IV_validation.py:224` hard-codes `stride=1`, while the parameter `stride` (default 5)
  is accepted and stored (`:72, :95, :501`). `alpha`, `window`, `horizon` and `depth` are re-supplied
  by hand, and the checkpoint carries none of them.
- **Impact.** A model can silently be evaluated with labels different from those it was trained on.
- **How to verify a fix.** Evaluation reads the training run's effective config and fails on a
  mismatch.

### N10 — Raw-price lookup uses clipped dates (medium)
- **Evidence.** `IV_validation.py:153-156` builds `book_btc_usdt_<clipped start>_<clipped end>`. Any
  request not aligned with file boundaries finds no raw file. `raw_price` then becomes zeros (`:311`),
  and `trading_strategy` divides by it.
- **Impact.** The reported run worked only because the request matched `…_20250305_20250310`.
- **How to verify a fix.** A test with a request inside a file range gets non-zero raw prices, or a
  clear error.

### N11 — Failures that leave output looking complete (medium)
- **Evidence.**
  - An unreadable file is skipped and its neighbours glued together (`gpu_loaders.py:100-102`).
  - Exceptions while attaching timestamps and prices are printed and swallowed
    (`IV_validation.py:319-323`), after which the predictions file is silently not written.
  - `warnings.filterwarnings('ignore')` is set at import of `trading_strategy.py:12`, which hides
    warnings for the whole process, including the notebook.
- **How to verify a fix.** Tests that a corrupt input raises and that no output is written.

### N12 — Training ignores the requested date range inside files; boundary rows duplicated (medium)
- **Evidence.** `find_normalized_files` selects files by filename overlap and `GPUCachedDataset` loads
  them whole (no `received_time` filter). `IV_validation` does filter.
- **Impact.** The training range is "whole files that touch the range", and boundary days may appear
  twice (H7).
- **How to verify a fix.** Dataset timestamps lie within the configured range and are strictly
  increasing.

### N13 — Feature layout differs from what the README describes (low)
- **Evidence.**
  - Column order is all bid levels, then all ask levels (§2.2).
  - The first 1 × 2 stride-2 conv pairs price with size. The second pairs **adjacent levels on the same
    side**, not bid with ask at the same level.
  - README/model_architecture.md:7 says "adjacent bid/ask levels".
- **Impact.** Not a bug, but an undocumented deviation from DeepLOB's `[ask_p, ask_v, bid_p, bid_v]`
  per-level layout.
- **How to verify.** Decide the layout explicitly and assert the column order in a test.

### N14 — Visualisation scripts do not match the pipeline's outputs (medium, blocks running)
- **Evidence.**
  - `model_sentiment_visualization.py:269` requires `ask_0_price`, but `IV_validation.py:623-628`
    writes `received_time, prediction, normalized_price, raw_price`.
  - `V_…py:360` applies a range selector to subplot row 3 of a 2-row figure, so it has no effect.
  - The tracked `prediction_rolling_avg_predictions.html` and `results/vamp_midprice_extreme-RL/*` have
    no generating code at HEAD.
- **How to verify a fix.** A smoke run from predictions to figure on synthetic data.

### N15 — Backtest metric definitions (medium, adds to H6)
- **Evidence.** In `trading_strategy.py`:
  - `total_return` is a simple sum (`:233`), while drawdown uses compounded returns (`:254-257`) and
    buy-and-hold is compounded (`:214-217`).
  - Trades with exactly zero profit count as losses (`:230`). The 29 % win rate therefore hides a
    large share of zero-move trades.
  - Days without trades are absent from the Sharpe series.
- **Impact.** Scale of the effect: 96,066 trades averaging 3.03 s. At a fee of 0.1 % per side
  (illustrative, not a project value), costs would be ~192 return units against a gross of +0.10.
- **How to verify a fix.** The fee/spread acceptance tests already listed under D6.

### N16 — Saved notebook outputs are not from the code shown (medium, reproducibility)
- **Evidence.**
  - `validation_and_strategy.ipynb` cell 2 code writes `…_20250310.parquet`, but its output shows
    `…_202503101.parquet`.
  - Cell 4 (validation) has `execution_count: None` and truncated output.
  - The environment path in the output is `rapids-25.02/python3.10`.
  - The predictions file the trading cell reads was produced elsewhere.
- **Impact.** Notebook outputs cannot be used as evidence of what the current code does.

### N17 — Input data has no version and comes from mutable sources (medium)
- **Evidence.**
  - Data comes from lakeapi, and no client version, request or checksum is recorded.
  - The sample comes from Google Drive share links (`validation_and_strategy.ipynb` cell 2).
  - The listing in that notebook shows a normalised `…_20250301_20250305` with no matching raw file,
    and a raw `…_20240101_20240115` with no normalised one. The local normalised set was not produced
    from the local raw set.
  - `II_…` reads `./data`, the notebook expects `./data_raw`, and `.gitignore` ignores `data_raw/` but
    not `data/`.
- **How to verify a fix.** Input references with checksums in each run record.

### N18 — Interactive prompts inside pipeline code (low, blocks unattended runs)
- **Evidence.** `IV_validation.py:566` and `model_sentiment_visualization.py:291` call `input()`.

### N19 — Misleading diagnostic in the quality notebook (low)
- **Evidence.** `data_quality_check.ipynb` cell 6 reports "accuracy 16.72 %" by comparing predictions
  with the **next row's** price direction, which is not the label definition. It should not be read as
  model accuracy.

### N20 — Minor code smells with no effect on results (low)
- `time.perf_counter()` called on every Inception forward and never used (`deeplob_optimized.py:159`).
- Deprecated `torch.cuda.amp` imports, and duplicate imports (`III…py:13-14`).
- GPU-side confusion-matrix code duplicates the sklearn result (`III…py:299-315`,
  `IV_validation.py:349-368`).

---

## 5. What could not be verified, and what would be needed

| Question | Needed |
|---|---|
| How many rows are duplicated at file boundaries, and whether lakeapi's `end` is inclusive | The raw files, or a lakeapi sample request for two adjacent ranges |
| Time zone of `received_time`. The day grouping in `II_…` and `trading_strategy` depends on it, and comparing a tz-aware column with naive datetimes (`IV_validation.py:142`) would raise. | One raw file's schema |
| Whether 10.26 % is chance under N1 | The predictions file plus a permutation test (null distribution of the strategy return), or a rerun with ordered predictions |
| How much of the reported F1 comes from the H2/N2 artifact rather than signal | Rebuild labels from raw mid on the same data and re-evaluate the checkpoint; compare with simple baselines (persistence, level-1 imbalance) |
| Class balance of the current α on real returns | Raw mid for the train period |
| Whether `signal_threshold = 3` or other choices were tuned on the March period | Not recorded. Only the author can say. |
| Which runs produced `best_deeplob.pt`, `best_deeplob_file1.pt`, `best_deeplob_parallel.pt`, and why `best_deeplob_.pt` has a different Inception layout | No metadata in the files. Only git dates (`5741a9f`) are available. |
| GPU-only numerical behaviour (AMP, TF32, cuDNN benchmark nondeterminism) | A CUDA machine. Not available here. |
| Exact environment of the reported runs beyond "RAPIDS 25.02, Python 3.10, RTX A500" | Not recorded |
| Whether `results/vamp_midprice_extreme-RL/*` relate to the thesis results | Code deleted from the repo; would need `git show b07e7a4` and the author |

---

## 6. Statements in `docs/project/` contradicted by the findings

| File:line | Statement | What the code shows |
|---|---|---|
| `known-defects.md:114-115` (D6) | open positions are closed at "the first price of the next day" (lines 101–108) | That block is unreachable. Positions close at the **last row of the same day** (`trading_strategy.py:180-192`). |
| `known-defects.md:141` (D8) | `IV_validation.py` lines 41–49 "do the same" (call `get_device_name` at import) | `IV_validation.py:43` guards with `torch.cuda.is_available()`. It fails only because it imports `deeplob_optimized`. |
| `known-defects.md:143-144` (D8) | "Importing any of these modules on macOS fails" | `gpu_loaders`, `trading_strategy`, `V_…` and `model_sentiment_visualization` import fine on CPU. The model path also fails *after* import, because of float16 batches. |
| `known-defects.md:156-157` (D9), `file-map.md:14` | `single_model_parallelism.py` is "an older copy … (hundreds of differing lines)"; "Older, diverged copy … keep nothing" | It is logically identical to `III_…`. The differing lines are comments, plus the correct `gpu_loaders` import and a missing `__main__` guard. `III_…` is the one that cannot import. |
| `known-defects.md:84-86` (D4) | "the README reports the same numbers as the test result" | README reports the val numbers as "test" **and** a separate 5–10 March evaluation. The March evaluation exists but is contaminated (H1, H2). |
| `known-defects.md:202-203` (D13) | predictions "aligned to prices by truncating arrays to equal length … and by a time merge" | Correct but incomplete. The material defect is that predictions are in **random order** and offset by a window (N1), which invalidates every trading result. Its acceptance test ("shuffling batch order does not change the saved output") is the right one. |
| `known-defects.md:48-52` (D2) | label is "not a return: it explodes near zero and flips sign for negative values" | Correct and confirmed by a synthetic test. Understated: it also makes the label partly readable from the input (N2). |
| `known-defects.md:33-35` (D1) | "the first days of a file are scaled with … days that come after them" | Correct. Stronger in fact: **only** the file's own last 5 days are used; earlier files never contribute. |
| `data-contract.md:33-34` | "Observed in the original 16-day sample: … inter-arrival 0.04–6 s, largest gap 10.3 s" | Two different samples: 0.04–6.17 s comes from the 5-day March predictions file, 10.28 s from the Oct 15–31 normalised data. |
| `file-map.md:8` | `I_lakeapi.ipynb` "Downloads `book` in 15-day chunks"; drop "in-memory concat" | The notebook makes one `load_data` call for one hard-coded range (here 16 days). There is no concat. Chunking was done by editing and re-running the cell. |
| `file-map.md:13` | `III_single_model_parallelism.py` becomes `hft/train/` | Fine as a target, but note it does not import at HEAD (N5). |
| `refactor-plan.md:17-18` | old metrics "were produced with look-ahead normalisation and invalid labels" | True for the classification metrics. The trading metrics have an additional, independent invalidation: shuffled predictions (N1). |

The other files under `docs/project/` (`evaluation-protocol.md`, `data-download.md`,
`local-pipeline-requirements.md`) describe intended behaviour, not the current code. Nothing in them is
contradicted. Several of their rules (no fills at mid, time-based horizon, embargo, test guard) are
exactly what the findings above show missing.
