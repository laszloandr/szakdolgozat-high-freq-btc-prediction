# Downloading and converting the Bybit order book archive

`hft ingest` fills the order book store one UTC day at a time from Bybit's free historical archive
(BTCUSDT, spot or linear perpetual). The format it relies on is recorded in `bybit-format-notes.md`; the stored schema
and layout in `data-contract.md`. The developer runs the full period; it takes hours. It was run
for spot on 2026-12-06 (see "Measured"). The perpetual (ADR 0009, 2026-12-16) is next.

| | Spot | Linear perpetual |
|---|---|---|
| Config | `configs/bybit-spot-btcusdt.yaml` | `configs/bybit-perp-btcusdt.yaml` |
| Levels per side in the archive (`{DEPTH}`) | 200 | 500 before 2025-08-21, then 200 |
| Download | 39 GB of zips | 126 GB of zips, at most 3 days on disk at once |
| Store | 22.3 GB | about 23 GB expected |

Both name their files alike from 2025-08-21 on, so each config has its own `raw_dir`.

The previous source (lakeapi, Binance spot) was paid, its data is no longer available, and it has
been removed. Nothing produced from it is comparable with the Bybit data: different exchange,
different feed, different sampling.

## Source

- One zip per UTC day: `{base_url}/{market}/{SYMBOL}/{YYYY-MM-DD}_{SYMBOL}_ob{DEPTH}.data.zip`, with
  `base_url = https://quote-saver.bycsi.com/orderbook`. Fetched directly by URL; the web page's
  one-week selection limit does not apply.
- The zip holds one JSON-lines file of snapshot and delta messages for the full published book.
- A day saved by a browser into the raw directory, zipped or unzipped
  (`…_ob200.data`), is used as-is and never downloaded again.

## One loop, three components

```
for each day of [start, end], in date order:
    stop cleanly if free disk < min_free_disk_gb (data root or raw directory)
    download   raw file into raw_dir unless already present         hft.data.ingest.download_step
    convert    stream it, rebuild the book, write the day's Parquet  hft.data.ingest.convert_step
    verify     re-open the Parquet and check it                      hft.data.ingest.verify_step
    cleanup    delete the raw file if provably safe                  hft.data.cleanup.cleanup_day
```

- **Download.** Writes `<name>.part`, fsyncs, checks the body's MD5 against the server's etag
  (a plain MD5 for these files), then renames. Retries with exponential backoff
  (`download.retries`, `download.backoff_s`, doubled each time); a 404 is not retried. A leftover
  `.part` is never taken as a downloaded day.
- **Downloads run ahead** in a pool of `download.workers` threads, but at most
  `download.max_raw_days` downloaded, not-yet-processed raw days exist at any moment. The period is
  never downloaded up front: 583 days are 39 GB of zips.
- **Convert.** Streams the file line by line straight from the zip (no unzipped copy, never the
  whole day in memory), rebuilds the full book on exact fixed-point price keys, and writes one row
  per message whose clock falls inside the day, in row groups, to `YYYY-MM-DD.parquet.tmp`. The
  file is renamed into place only if no check with severity `fail` fired; a failed day keeps no
  Parquet. Reconstruction rules: `src/hft/data/reconstruct.py`.
- **Verify.** Re-opens the file: exact schema, row count equal to the rows the conversion emitted
  (one per message inside the day), `ts` and `cts` non-decreasing.
- **Cleanup.** See below. With `--cleanup-dry-run` it only reports.

Each component also runs on its own: `hft ingest download|convert|verify --date D`,
`hft ingest cleanup [--date D] [--dry-run]`.

## Rerunning

Rerunning the same command continues where it stopped. A day whose manifest says verified (and
whose Parquet exists) is skipped; only its leftover raw file, if any, is offered to cleanup. A day
that failed is retried. A killed run leaves at most a `.part` or `.parquet.tmp`, which nothing
treats as complete.

## Deleting raw files safely

A raw file is deleted only if all of these hold (`src/hft/data/cleanup.py`):

1. the day's manifest lists it, under one of the two names a raw file of that day may have;
2. it is a regular file, not a symlink, directly inside `raw_dir`;
3. the manifest records the day as converted and verified, with no failure;
4. its sha256 equals the checksum recorded at conversion;
5. the day's Parquet re-opens and passes verification again;
6. `delete_raw` is true and this is not a dry run.

Nothing is deleted by pattern. Files in `raw_dir` that no manifest lists are reported and left
alone. A day that failed conversion or verification keeps its raw file and is reported. The
standalone `hft ingest cleanup` applies the same rules to raw files left by earlier runs.

Deleting raw files makes the conversion choices final: re-converting a day (for example with more
levels) needs a new download.

## Integrity checks and violations

Recorded per day in the manifest with counts and up to 20 examples each.

| Check | Fires when | Severity in `configs/bybit-spot-btcusdt.yaml` |
|---|---|---|
| `crossed_book` | best bid ≥ best ask on an emitted row | fail |
| `thin_side` | fewer than `levels` levels on a side | warn |
| `nonpositive` | a price ≤ 0 or a size < 0 in a message (not applied; rows invalid until the next snapshot) | fail |
| `gap` | more than `gap_max_s` between consecutive rows on the clock | warn |
| `delete_missing` | a delta deletes a level that is not in the book | warn |
| `snapshot_mismatch` | a restating snapshot (same `u` as the previous message) differs from the book | fail |

Sequence violations are not configurable: they are recorded and make rows invalid (`valid = false`)
until the next snapshot. They are `update_gap` (a delta's `u` is not the previous `u` + 1),
`seq_not_increasing`, `ts_backwards`, `cts_backwards` and `delta_before_snapshot`.

Snapshots are counted by kind: `opening`, `restatement`, `restart` (`u = 1`, Bybit's service
restart after an outage; seen twice on 2026-12-03) and `resync`. Only restatements are compared.
Every restart, resync, and snapshot that restores the book after a violation starts a new `segment`
in the rows (the manifest records the number of segments); a window or horizon must not cross one.

## Manifest (`<store>/_manifest/YYYY-MM-DD.json`)

One file per day, written atomically:

- `source`: `download` (url, etag, attempts) or `local` (path, when found);
- `raw`: path, bytes, sha256;
- `conversion`: message counts by type and position (`in_day`, `before_day`, `after_day`), rows,
  invalid rows, first and last timestamp (ms, on the clock), checks, violations, snapshot kinds,
  closing snapshot result, warnings, failed checks, levels, Parquet path and bytes;
- `verification`: problems found, time;
- `status`: time of `downloaded`, `converted`, `verified`, `raw_deleted`, and `failed`
  (phase and reason);
- `runs`: the run id of each phase.

`hft ingest report` prints one line per day from these files.

## Run record

Every execution (`run`, `download`, `convert`, `verify`, `cleanup`) is a tracked run under
`<data_root>/runs/<run_id>/` (`src/hft/runner/record.py`): effective config, code version and dirty
flag, environment, per-day outcome, input references (path, bytes, sha256, source per day), peak
memory, stop reason, reproducibility gaps. `hft runs list|show|diff` reads them. `report` is
read-only and creates no run.

## Configuration (`ingest` section)

`source`, `market`, `symbol`, `source_depth`, `start`, `end` (inclusive), `raw_dir`, `levels`,
`clock`, `gap_max_s`, `min_free_disk_gb`, `delete_raw`, `download.{base_url, workers, max_raw_days,
retries, backoff_s, timeout_s}`, `checks.{crossed_book, thin_side, nonpositive, gap, delete_missing,
snapshot_mismatch}`. Output goes to `<run.data_root>/lob/<source>-<market>-<symbol>/`.

## Measured (samples 2026-12-05, full run 2026-12-06)

| | |
|---|---|
| Days in the period (2025-05-01 → 2026-12-04) | 583, all published |
| Download volume (HEAD on every day) | 39.3 GB, 18–171 MB per day, mean 67 MB |
| Download speed | about 8 MB/s |
| Conversion time | about 0.22 s per MB of zip + 3 s; 7–37 s per day |
| Three consecutive days end to end (399 MB of zips) | 135 s |
| Parquet per day | 13–106 MB; 0.29–0.76 × the zip size |
| Peak memory of a run | about 500 MB, of which about 256 MB is the imported libraries |

Estimate for the full period: about 3.5–4 hours; 12–30 GB of Parquet (about 24 GB at the median
ratio); raw files on disk at any moment at most `max_raw_days` zips plus the one being converted.

**Actual full run (2026-12-06, run `20261206T092254Z-f55d3a`, clean tree):**
- 583 of 583 days verified and their raw files deleted.
- 2 h 51 min (10,254 s); peak memory 550 MB.
- 22.3 GB of Parquet.
- Data observations from the run: `data-contract.md` and `bybit-format-notes.md`.

## Checklist

- [x] Re-running the same command downloads and converts nothing that is verified
- [x] A killed download or conversion leaves nothing that passes as complete
- [x] Cleanup refuses unverified days, changed files, symlinks and paths outside `raw_dir`
- [x] Tests use hand-written messages; no network in tests

## Legacy sample files (reference only)

`validation_and_strategy.ipynb` downloads two files from Google Drive share links. They are recorded
here because that notebook is replaced in phase 9. Do not fetch them automatically. They are not
inputs to the new pipeline: they are Binance data from lakeapi, the raw file follows the old 5-day naming with overlapping boundaries
(D7), and the normalised file carries the look-ahead of D1.

| File | Content | Link |
|---|---|---|
| `book_btc_usdt_20250305_20250310.parquet` | raw book, 20 levels, 2025-03-05 → 2025-03-10 | https://drive.google.com/file/d/1PDzhgYNHmekLSUsYIw4YWebEW2gaVeV0/view?usp=sharing |
| `norm_book_btc_usdt_20250305_20250310.parquet` | old normalised output of `II_preprocessing_normalize_data.py` | https://drive.google.com/file/d/1mC0EEoo5neMkAly5cnzaxo0S-S6lfsUz/view?usp=sharing |

The raw file is the input for the optional permutation test of the old trading result (decision 4 in
`implementation-plan.md`).
