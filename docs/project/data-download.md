# Downloading from lakeapi

Goal: a resumable, idempotent `hft ingest` that fills `$HFT_DATA_ROOT/raw/` one UTC day at a time.
The user runs the bulk download; Claude writes and tests the code with the free sample data.

## Before writing code

1. Read the installed client's real signature: `uv run python -c "import lakeapi; help(lakeapi.load_data)"`.
   Do not rely on the old notebook or on memory for parameter names.
2. Find out how the installed version controls its on-disk cache (`.lake_cache` in the working
   directory by default). The ingest must not leave a second copy of the data there: disable the cache
   if the client allows it, otherwise point it at a temp directory and delete it after each day.
3. Develop against `lakeapi.use_sample_data(anonymous_access=True)`.

## Rules

- **One request per UTC day**, `[00:00, 24:00)`. The original 15-day requests hit payload limits and
  produced overlapping file boundaries. Daily requests avoid both and make failures cheap.
- **Resumable:** skip a day whose file exists and whose manifest row verifies (row count + sha256).
- **Atomic:** write to `data.parquet.tmp`, fsync, rename. A crash never leaves a half file that looks
  complete.
- **Lossless raw:** keep all 20 levels and all columns, original dtypes (prices Float64). Depth and
  dtype reduction happen in the feature cache, not here.
- **Normalise on write:** sort by `received_time`, drop exact duplicate rows, drop rows outside the day.
- **Format:** Parquet with zstd; compression level and row-group size from config.
- **Concurrency:** a small thread pool sized from config. The remote side is slow; more workers
  mostly add failures. Peak memory is `workers x one day`.
- **Retries:** exponential backoff with jitter, attempt limit from config; after that record the failure
  and continue with the next day. Never abort the whole range for one bad day.
- **Credentials:** from the environment / AWS profile only. Never in the repo, config files or logs.
- **Warm-up:** the range to download is derived from the split config plus the normalisation window,
  so the first training day has its warm-up days.

## Manifest (`raw/_manifest.parquet`)

One row per `(table, exchange, symbol, date)`:
`rows, first_ts, last_ts, max_gap_s, n_gaps_over_threshold, n_duplicates_dropped,
n_origin_time_zero, bytes, sha256, lakeapi_version, downloaded_at`.

## Quality gate per day

Fail the day (do not write it as complete) if any of these holds:

- zero rows, or fewer than `cfg.ingest.min_rows_per_day`
- `received_time` not non-decreasing after sorting, or null
- crossed book: `bid_0_price >= ask_0_price` in more than `cfg.ingest.max_crossed_frac` of rows
- any required price/size column missing

Warn (write, but flag in the manifest) for large gaps and epoch-zero `origin_time`.

## CLI

```
uv run hft ingest --config configs/<x>.yaml [--dry-run]   # range, table, symbol come from config
uv run hft ingest --verify            # re-hash files against the manifest
uv run hft ingest --report            # per-day table: rows, gaps, status
```

`--dry-run` lists missing days and, after the first real day exists, estimates total disk use from its
size. Check free disk space before starting and stop if the estimate does not fit.

## Checklist

- [ ] Re-running the same command downloads nothing and exits 0
- [ ] Killing the process mid-day leaves no file that passes verification
- [ ] No `.lake_cache` growth after a run
- [ ] Manifest row count equals number of day directories
- [ ] Unit tests use synthetic frames; no network in tests

## Legacy sample files (reference only)

`validation_and_strategy.ipynb` downloads two files from Google Drive share links. They are recorded
here because that notebook is replaced in phase 9. Do not fetch them automatically. They are not
inputs to the new pipeline: the raw file follows the old 5-day naming with overlapping boundaries
(D7), and the normalised file carries the look-ahead of D1.

| File | Content | Link |
|---|---|---|
| `book_btc_usdt_20250305_20250310.parquet` | raw book, 20 levels, 2025-03-05 → 2025-03-10 | https://drive.google.com/file/d/1PDzhgYNHmekLSUsYIw4YWebEW2gaVeV0/view?usp=sharing |
| `norm_book_btc_usdt_20250305_20250310.parquet` | old normalised output of `II_preprocessing_normalize_data.py` | https://drive.google.com/file/d/1mC0EEoo5neMkAly5cnzaxo0S-S6lfsUz/view?usp=sharing |

The raw file is the input for the optional permutation test of the old trading result (decision 4 in
`implementation-plan.md`).
