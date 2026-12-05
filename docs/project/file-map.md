# File map

Where each existing file goes. Move with `git mv` where a file has a clear successor, so history
follows; delete where nothing is kept.

| Existing file | What it does | Becomes | Keep | Drop or fix |
|---|---|---|---|---|
| `I_lakeapi.ipynb` | Downloads `book` in 15-day chunks | `hft/data/ingest.py` | table/symbol/exchange arguments | chunk size, file naming, in-memory concat, notebook form |
| `data_quality_check.ipynb` | Row counts, gaps, feature stats (cuDF/CuPy) | `hft/data/gaps.py`, ingest quality gate, `hft ingest --report` | the checks themselves | cuDF/CuPy, use of `origin_time` |
| `II_preprocessing_normalize_data.py` | "Rolling" z-score per 15-day file | `hft/features/normalize.py` | idea of pooled mean/variance from per-day sufficient statistics | update-then-normalise order (D1), per-file statistics, normalising all 20 levels into a copy of raw |
| `gpu_loaders.py` | Loads everything to GPU, windows, labels, split | `hft/data/loader.py`, `hft/labels/`, `hft/data/windows.py` | index-based windowing with stride | label from normalised mid (D2), `float16`, whole dataset on device, fractional split, no gap handling |
| `deeplob_optimized.py` | File discovery + `InceptionModule` + `DeepLOB` | `hft/models/deeplob.py` | layer structure, channel allocation logic | import-time CUDA calls and prints, file discovery, hard-coded data path, `time` calls in `forward` |
| `III_single_model_parallelism.py` | Trainer with micro-batches and AMP | `hft/train/` | AdamW, early stopping on a val metric, checkpoint on improvement | AMP, GradScaler, `split_batches`, hard-coded hyper-parameters in `main`, checkpoints in repo |
| `single_model_parallelism.py` | Older, diverged copy of the trainer | — | nothing | everything (D9) |
| `IV_validation.py` | Evaluates a checkpoint on a date range | `hft/eval/` | metric set, confusion matrix, prediction export | temp-parquet round trip (D13), `ask_0_price` as "raw price", hard-coded paths, sklearn + hand-rolled duplicate metrics |
| `trading_strategy.py` | Consecutive-signal long/short rule | `hft/backtest/` | signal-streak entry/exit rule as one strategy | zero costs, single price series, daily "sessions", 252-day Sharpe (D6) |
| `V_trading_strategy_visualization.py`, `model_sentiment_visualization.py` | Plotly HTML reports | `hft/viz/` | figure ideas: price + signals, rolling prediction average | plotting every tick, writing into `results/` |
| `validation_and_strategy.ipynb` | Demo driver; downloads sample data | `hft` CLI | — | notebook as pipeline entry point |
| `obsolete/`, nested `szakdolgozat-high-freq-btc-prediction/` | Dead copies and stray outputs | — | nothing | everything |
| `README.MD`, `README/*.md` | Thesis documentation | `README.md`, `docs/` | architecture description (after checking it against the code) | RAPIDS/WSL setup, reported metrics |
| `models/*.pt`, `results/**` | Checkpoints and reports produced under the defects | untracked | — | any use as reference numbers |
