# File map

Where each existing file goes. Move it with `git mv` where it has a clear successor, so its history
follows. Delete it where nothing is kept. The phase numbers refer to `implementation-plan.md` §4.
The module layout is in §3 of that file.

| Existing file | What it does | Becomes (phase) | Keep | Drop or fix |
|---|---|---|---|---|
| `I_lakeapi.ipynb` | One `lakeapi.load_data(table="book")` call for one hard-coded range; chunking was done by editing and re-running the cell | `hft/data/ingest.py` (2) | table/symbol/exchange arguments | multi-day requests, file naming, notebook form |
| `data_quality_check.ipynb` | Row counts, gaps, feature stats (cuDF/CuPy) | `hft/data/gaps.py`, ingest quality gate, `hft ingest --report` (2) | the checks themselves | cuDF/CuPy, use of `origin_time` |
| `II_preprocessing_normalize_data.py` | "Rolling" z-score per 15-day file; in practice each file is scaled with its own last 5 days | `hft/features/normalize.py` (3) | idea of pooled mean/variance from per-day sufficient statistics | update-then-normalise order (D1), per-file statistics, normalising all 20 levels into a copy of raw |
| `gpu_loaders.py` | Loads everything to the GPU, windows, labels, split | `hft/datasets/windows.py` (5); labels to `hft/labels/` (4) | index-based windowing with stride | label from normalised mid (D2), `float16` (D15), whole dataset on device, fractional split, random sampler on val (D14), no gap handling |
| `deeplob_optimized.py` | File discovery + `InceptionModule` + `DeepLOB` | `hft/models/deeplob.py` (6) | layer structure, channel allocation logic | import-time CUDA calls and prints, file discovery, hard-coded data path, `time` calls in `forward`, implicit column layout (D18) |
| `III_single_model_parallelism.py` | Trainer with micro-batches and AMP. Does not import at `490027e` (imports the renamed module `gpu_dataset`). | `hft/train/` (7) | AdamW, early stopping on a val metric, checkpoint on improvement | AMP, GradScaler, `split_batches`, gradient accumulation, hard-coded hyper-parameters in `main`, checkpoints in repo |
| `IV_validation.py` | Evaluates a checkpoint on a date range | `hft/eval/` (7) | metric set, confusion matrix, prediction export | temp-parquet round trip (D13), shuffled and position-stamped predictions (D14), `ask_0_price` as "raw price", hard-coded paths and `stride`, sklearn + hand-rolled duplicate metrics, `input()` |
| `trading_strategy.py` | Consecutive-signal long/short rule | `hft/backtest/` (8) | signal-streak entry/exit rule as one strategy | zero costs, single price series, same-row fills, end-of-day close, simple-sum return, 252-day Sharpe (D6), global `filterwarnings` |
| `V_trading_strategy_visualization.py`, `model_sentiment_visualization.py` | Plotly HTML reports | `hft/viz/` (9) | figure ideas: price + signals, rolling prediction average | plotting every tick, writing into `results/`, `input()` |
| `validation_and_strategy.ipynb` | Demo driver; downloads sample data | `hft` CLI plus one output-free viewer notebook (9) | — | notebook as pipeline entry point. Sample links recorded in `data-download.md` |
| `legacy/` (was `obsolete/`) | Dead copies (`btc.ipynb`, an older `model_sentiment_visualization.py`); locally also the old `models/`, `results/` and stray output, all ignored by git | stays as reference | reference only | never imported, never used as reference numbers |
| `README.md`, `README/*.md` | Short README since phase 0; `README/*.md` are the old thesis notes | `README.md`, `docs/` (10) | architecture description (after checking it against the code) | RAPIDS/WSL setup, reported metrics |
| `requirements.txt` | Pins that do not match the environment that produced the results | `pyproject.toml` + `uv.lock` (1) | — | everything |

Already handled in phase 0:
- `single_model_parallelism.py`: deleted. Its logic was identical to `III_…`.
- The nested `szakdolgozat-high-freq-btc-prediction/`: moved to `legacy/stray-output/`.
- `models/` and `results/`: removed from git tracking and moved to `legacy/`.
