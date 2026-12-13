# ADR 0005: The windowed dataset, sample reading and the data-path measurement

- **Status:** accepted, 2026-12-13 (plan approved by the developer on 2026-12-12 and 2026-12-13).
  Implemented in phase 5 on branch `refactor/phase-5-windows`.
- **Deciders:** the developer (decisions and values), Claude (evidence, design and wording).
- **Related:**
  - `implementation-plan.md` §3, §4 (phase 5) and §6 (decisions 7, 10, 15, 19, 20, 28–30);
  - ADR 0002 (A2, A9, A13, A18–A20, B5–B7, B10), ADR 0003 (A3, C4);
  - `data-contract.md` ("Feature cache and `WindowDataset`"), `evaluation-protocol.md` ("Splits",
    "Decision points");
  - known defects D1, D3, D4, D14.

## Context

Phase 5 builds the only way models see data: which grid points are samples, how training samples
them, and how a batch turns cache rows into normalised inputs (decision 23). The review before the
plan (2026-12-12) found five points the earlier documents left open or contradictory:

1. **Cache keys.** Every pipeline stage listed `hft.config` among its code modules, so the new
   `dataset` section would have changed the key of every stage and rebuilt the 45 GiB feature cache,
   and so would every later phase's section.
2. **Training offset.** ADR 0003 A3 asked for "a new random offset in every epoch" and also for
   "over `stride` consecutive epochs every valid point serves once". Independent draws do not
   guarantee the second (offsets 3, 1, 3, 0, 4 never use 2).
3. **Loader API.** `data-contract.md` described a `LobLoader` with `bars()` (deferred, ADR 0004 A8)
   and a `windows()` that "builds the cache if missing" (caches are built only by stages).
4. **Sample shape.** Plan §3 and the phase-5 table returned `(x, y, ts)` per sample, while ADR 0002
   B7 needs a separate auxiliary block and decision 23 transforms per batch.
5. **Embargo rule.** Phase 1 said window + horizon, phase 5 and the protocol window + horizon +
   stride.

**Sizes (2026-12-12, label cache `3333e987…`):** 193.6 million labelled train points (428,239 a
day), so a training epoch at stride 5 is about 38.7 million samples; 25.5 million labelled val
points, all of which a val pass evaluates (decision 19). One sample reads about 18.6 KB of the cache
at `W` = 100 and about 276 KB at `W` = 1500.

## A. Decided by the developer

1. **One module per config section; a stage's key covers the modules of the sections it declares
   (2026-12-12).**
   - The section models live in `hft.sections.<section>`; `hft.config` only aggregates them, adds
     the checks across sections and loads the file. No stage lists `hft.config` among its code
     modules any more.
   - The runner adds, for each declared config section, the module that defines its model to the
     stage's code hash (`hft.runner.cache.code_modules`), so a change to a section's rules still
     invalidates exactly the stages that declare it.
   - Consequence: the keys of all four stages change once with this ADR, and the pipeline is
     rebuilt once (about 5–7 minutes, a new 45 GiB feature cache); later phases that add sections
     change no existing key. The old caches are deleted only after asking the developer.
   - Rejected: leaving the keys as they were and rebuilding in every phase that adds a section.
2. **Training offset: a seeded permutation per cycle, by grid position (2026-12-12).** Epochs
   `c·s … c·s + s − 1` (`s` = `train_stride`) use the offsets of one permutation of `0 … s−1`,
   drawn from `SeedSequence([run seed, 0, c])`. Epoch `e` uses the points whose grid position since
   midnight, `ts // grid`, is `offset(e)` modulo `s`. So each cycle of `s` epochs uses every valid
   point exactly once, and the offsets do not depend on gaps or on where a day's grid starts. The
   training order is shuffled from `SeedSequence([run seed, 1, e])`. This clarifies ADR 0003 A3.
   Rejected: independent draws per epoch.
3. **`W` = 100 in the real config (2026-12-12).** The decision-7 value; decision 20 (100 or 1500)
   stays open until the phase-6 timing. The code is tested with both.
4. **σ floors in config: the rounded values of ADR 0002 A18/A19, all six always (2026-12-12).**
   `mid_return` 5.6·10⁻⁶, `obi_l1` 0.250, `obi_l10` 0.176, `net_ofi` 0.088 BTC,
   `absolute_ofi_sum` 0.078 BTC, `net_ofi_deep` 0.179 BTC. Evidence: feature report `3f7688…`
   (452 train days), whose exact half-minima are 5.568·10⁻⁶, 0.24990, 0.17650, 0.08823, 0.07759
   and 0.17867; the rounding moves no floor by more than 0.6 % and none reaches the train minimum,
   so no floor binds on train. Config validation requires exactly the six model auxiliary columns,
   whatever the experiment's `aux` selects. Rejected: the unrounded values; floors only for the
   enabled columns.
5. **One `dataset` section; global shuffle (2026-12-13).**
   - `dataset: window, train_stride, price, volume, aux, sigma_floor`. The experiment's input
     configuration (ADR 0002 B10) lives here; phase 6 fills `DataSpec` from it. Rejected: splitting
     `price`, `volume` and `aux` into a phase-6 model section.
   - The training order is one seeded shuffle over all train days per epoch. A day-chunked shuffle
     is considered only if the measurement shows the disk to be the bottleneck, and then as the
     developer's decision.
6. **The data-path measurement, `hft bench-data` (2026-12-13).**
   - A tracked run of kind `bench` (run record, `metrics.json`); not a pipeline stage.
   - Config section `bench_data`: split `train`; windows 100 and 1500; batch sizes 256 and 1024
     (decision 10 stays open); orders sequential and shuffled; inputs E0 (`raw`, `raw`, none) and the
     most expensive one (`bps`, `log1p`, all six auxiliary columns); 50 batches per setting:
     16 settings.
   - Both orders read the same decision points (the training stride, the epoch-0 offset), so the
     comparison isolates the effect of shuffling (developer, 2026-12-13).
   - Recorded per setting: samples/s, cache MB/s read, output MB/s, batch latency (first, p50, p95,
     p99, max, mean; with 50 batches p99 is close to the maximum), peak memory, index build time,
     the number of training points per epoch and of val points, and the estimated duration of one
     training epoch and one val pass of the data path alone (no model compute; the phase-6 timing
     measures that). Per run: the hardware (CPU, cores, memory, OS, disk) and, per input, the days on
     which a σ floor binds.
   - Each setting runs in a fresh interpreter (`python -m hft.datasets.bench_worker`) that does not
     import torch, because `ru_maxrss` only grows within a process. `ru_maxrss` is normalised to
     bytes (macOS reports bytes, Linux and the BSDs kilobytes).
   - The settings of one order read disjoint slices of the epoch-0 points, in a recorded run order,
     so a later setting never re-reads an earlier one's samples from the page cache (validity
     review, C). The page cache is not purged: a true cold-cache measurement needs `sudo purge`
     before the run, which the bench does not call.
   - The run record lists the partitions read: train values for the measurement; val block ids and
     label existence only, to count the val decision points for the val-pass estimate.
7. **Chunked-shuffle measurement** (developer, 2026-12-13; decision 31). `hft bench-chunks`, a
   tracked run that measures the decision-29 fallback before anything in the data path changes:
   - Three strategies: `memmap` (the dataset's memmaps; the OS manages the page cache), `preload`
     (each chunk's days read into RAM before it is used) and `prefetch` (the next chunk read by a
     background thread while the current one is consumed, so at most two chunks are held).
   - Chunk sizes 8, 16, 32, 64 and 128 days; `W` = 100, `B` = 1024, the training stride (5); inputs
     E0 and `bps`/`log1p`/all six auxiliary columns; 3 repetitions, each with its own seeded draw of
     train days from the run seed; 3 consecutive chunks per setting, so a transition is measured.
   - Memory budget 8 GB of chunk data held at once (prefetch: two chunks); a setting over it is
     skipped and recorded as skipped. With 75–80 MB per day this skips `preload` at 128 days and
     `prefetch` at 64 and 128. The memmap strategy holds nothing explicitly.
   - Every strategy and input of one repetition and chunk size reads the same samples in the same
     order (the epoch-0 training points of the chunk's days, shuffled within the chunk; recorded as
     `order_sha256`); a test checks that the three strategies return identical batches.
   - Each setting starts cold: every file of its days is evicted from the page cache
     (`msync(MS_INVALIDATE)`, no root rights needed) and the record shows the resident fraction
     after eviction. `preload` and `prefetch` read with `F_NOCACHE`, so their copy is the only one.
   - The clock runs from the first load to the last batch, so the initial load and every transition
     count. Recorded: samples/s, estimated epoch (for `prefetch` the first load counts once per
     epoch), batch latency p50/p95/p99, per chunk the load, wait and consume times, peak RSS, the
     lifetime maximum physical footprint, the process's physical disk reads, and, sampled every
     0.25 s from the parent, memory pressure, swap in use and free memory; system-wide paging and
     disk-read deltas.
   - Data-only throughput is what is measured. For `prefetch` the record adds the model time per
     batch at which every later load would be hidden (`hide_loads_with_model_s_per_batch`); the
     real model time comes from the phase-6 timing.
   - Preloaded arrays are never written to disk; each setting's worker process holds them and ends.
     The production data path (`windows.py`) is unchanged; the worker serves RAM arrays through a
     subclass that only overrides where a day's columns come from.

## B. Design (part of the approved plan)

1. **Valid decision point.** Row `j` of a day is valid if `block[j] ≥ 0`, rows `j−W+1 … j` lie in
   one continuous run of one block id (a block id that reappears after an unusable point is a new
   run), `j ≥ W` (the row before the window, read for `mid_return`, exists; the edge rule puts it in
   the same block) and `y[j] ≠ −1`. The set does not depend on `price`, `volume` or `aux`, so every
   experiment sees the same samples (decision 22).
2. **Evaluation points.** Val, test and the backtest use every valid point in time order
   (decision 19). Stride 1 there is a protocol rule fixed in code, not a config value.
3. **Reading per batch, not per sample.** `WindowDataset.read(day, row)` returns a `Batch`:
   `level` float32 `[B, W, 40]` in the decision-8 layout, `aux` float32 `[B, W, K]` in schema order,
   `y` int64, `ts` int64 (the decision time, `ts[j]`; D14) and the day index. Per day of the batch
   it gathers rows `j−W … j` from the memmaps, applies `hft.features.represent` (the functions that
   computed the statistics) in float64, z-scores with the statistics of days D−k … D−1 (per kind for
   the level block; per column with its floor for the auxiliary block) and casts to float32. A
   non-finite value in a valid window raises, and so does a requested row that is not a valid
   decision point (a caller that builds its own rows cannot read across a gap). Plain numpy, no torch `DataLoader` or worker
   processes until a measurement calls for them.
4. **Checks when a dataset is built.** The warm-up split is refused (statistics only); the test
   split needs `allow_test=True`; the label cache must name this feature cache in its
   `_stage.json`, have the horizon and threshold of the `labels` config, the same grid and, per
   day, the same number of points and the same first `ts`; a zero or non-finite level σ fails (decision 15); the days on which a floor binds are
   listed in `floor_bound`, for the run record of the stage that uses the dataset (phase 7).
5. **Embargo check** (config validation): `embargo_days × 1 day ≥ (W + train_stride) × grid +
   horizon`, as the protocol states it. It is a conservative extra: the guarantee that no train
   window or horizon reaches the embargo comes from decision 6, every window and horizon inside one
   day's arrays. The check rejects an embargo of 0 days whenever a dataset is configured.
6. **Test-split guard.** A test parses `src/` and fails, outside an allow-list that phase 7 fills
   with the `hft eval --final` path, on any way to open the test split: passing `allow_test` other
   than the constant `False` or a forwarded parameter of a function whose `allow_test` defaults to
   `False` and is never reassigned; a parameter `allow_test` with another default; an assignment to
   `allow_test`; `**` keyword arguments to `days` or `WindowDataset`.

## Measured (2026-12-13, run `20261213T122541Z-a7bf66`)

Descriptive evidence for decisions 10, 20 and 29; it decides nothing by itself. Apple M4 Pro
(8 performance and 4 efficiency cores), 24 GB, macOS 26.5.2; feature cache `5976e1…`, label cache
`8b1926…`; train days, epoch-0 points at stride 5 (38.7 million at `W` = 100, 38.5 million at
`W` = 1500); page cache not purged; 347 s in all. The run is provisional (uncommitted tree); the
code is the one reviewed in C.

| Input | `W` | `B` | Order | Samples/s | Cache MB/s | Batch p50 / p95 / p99 (s) | Peak RSS (GB) | Data-path epoch (h) | Val pass (h) |
|---|---|---|---|---|---|---|---|---|---|
| E0 | 100 | 256 | sequential | 98,577 | 1,633 | 0.003 / 0.003 / 0.005 | 3.8 | 0.11 | 0.07 |
| E0 | 100 | 256 | shuffled | 1,856 | 31 | 0.138 / 0.152 / 0.155 | 4.4 | 5.79 | 3.82 |
| E0 | 100 | 1024 | sequential | 99,690 | 1,651 | 0.010 / 0.013 / 0.021 | 3.9 | 0.11 | 0.07 |
| E0 | 100 | 1024 | shuffled | 2,033 | 34 | 0.501 / 0.561 / 0.578 | 5.0 | 5.29 | 3.48 |
| E0 | 1500 | 256 | sequential | 7,608 | 1,873 | 0.032 / 0.034 / 0.061 | 4.0 | 1.41 | 0.92 |
| E0 | 1500 | 256 | shuffled | 936 | 230 | 0.285 / 0.333 / 0.364 | 5.2 | 11.44 | 7.52 |
| E0 | 1500 | 1024 | sequential | 7,706 | 1,897 | 0.126 / 0.153 / 0.256 | 5.0 | 1.39 | 0.91 |
| E0 | 1500 | 1024 | shuffled | 810 | 199 | 1.254 / 1.432 / 1.482 | 6.5 | 13.22 | 8.69 |
| max | 100 | 256 | sequential | 47,435 | 843 | 0.005 / 0.006 / 0.010 | 3.5 | 0.23 | 0.15 |
| max | 100 | 256 | shuffled | 1,196 | 21 | 0.207 / 0.242 / 0.253 | 4.0 | 8.99 | 5.93 |
| max | 100 | 1024 | sequential | 46,703 | 830 | 0.021 / 0.024 / 0.037 | 3.8 | 0.23 | 0.15 |
| max | 100 | 1024 | shuffled | 1,425 | 25 | 0.691 / 0.850 / 0.883 | 6.3 | 7.55 | 4.97 |
| max | 1500 | 256 | sequential | 3,307 | 874 | 0.075 / 0.083 / 0.122 | 3.8 | 3.24 | 2.13 |
| max | 1500 | 256 | shuffled | 635 | 168 | 0.406 / 0.473 / 0.526 | 5.6 | 16.86 | 11.08 |
| max | 1500 | 1024 | sequential | 3,287 | 868 | 0.302 / 0.319 / 0.514 | 5.5 | 3.26 | 2.14 |
| max | 1500 | 1024 | shuffled | 578 | 153 | 1.773 / 1.988 / 2.047 | 6.5 | 18.52 | 12.17 |

E0 = `raw`, `raw`, no aux; max = `bps`, `log1p`, all six auxiliary columns. "Data-path epoch" is
the epoch's points divided by that setting's throughput, and "val pass" the 25.5 million (`W` =
100) or 25.3 million (`W` = 1500) val points divided by it; for a val pass, which reads in time
order, the sequential rows apply. Neither includes the network.

Readings:
- At the same stride and the same points, the global shuffle is 49–54 times slower than time order
  at `W` = 100 and 5–10 times slower at `W` = 1500.
- Shuffled reads move only 21–34 MB/s at `W` = 100, against 1.6–1.9 GB/s in time order. A
  targeted diagnostic (2026-12-13, train days, `W` = 100, `B` = 1024, ad-hoc script, numbers
  below) shows that first-touch page faults of the memmaps, not the per-day calls of `read`, set
  this limit. The first reading of this table, which guessed the per-day calls, was wrong.

  | Measurement | E0 | max |
  |---|---|---|
  | shuffled batch, first touch (median of 20; epoch-3 points not read before) | 0.53 s | 0.89 s |
  | the same 20 batches repeated at once (pages warm) | 0.019 s | 0.049 s |
  | warm batch from 1 / 10 / 50 / 150 / 452 days | 9.6 / 8.8 / 10.3 / 13.1 / 18.4 ms | 20.3 / 20.9 / 23.1 / 29.1 / 39.0 ms |
  | cost of one per-day call (slope of the line above) | 0.02 ms | 0.04 ms |
  | share of a first-touch batch spent in `memmap.__getitem__` (cProfile) | 91 % | 93 % |

  A random window touches a separate page in each column file, so a shuffled batch makes
  thousands of small reads one after another; the 45 GiB cache does not fit in 24 GB of memory,
  so most are first touches. With warm pages the same reader gives about 54,000 samples/s for E0
  (about 12 minutes per epoch of the data path). A reader that merges days per call would gain
  little; keeping a chunk of days in memory (day-chunked shuffle) or reading pages ahead in
  parallel address the measured cost.
- No σ floor binds on any train day, for either input.
- Peak RSS 3.5–6.5 GB. It includes the index (row numbers as int64, about 1.5 GB for 194 million
  points) and the memmap pages the process touched.
- Whether to change anything (day-chunked shuffle, decision 29; reading several days per call;
  a smaller index) is for the developer to decide after this review; nothing is optimised yet.

## Chunked shuffle, pilot (2026-12-13, run `20261213T153456Z-e0dee1`)

The `C` = 8 pilot of A7 (one repetition, both inputs, all three strategies; 24 train days, 2.06
million samples per setting; 217 s in all; provisional). Every setting started with 0 % of its
files resident.

| Input | Strategy | Samples/s | Data-path epoch (min) | Batch p50 / p95 / p99 (ms) | Load per chunk (s) | Consume per chunk (s) | Footprint max (GB) | Peak RSS (GB) | Process disk read (GB) |
|---|---|---|---|---|---|---|---|---|---|
| E0 | memmap | 75,295 | 8.6 | 8.9 / 15.5 / 162.5 | – | 9.1 | 3.84 | 6.57 | 1.78 |
| E0 | preload | 107,995 | 6.0 | 9.1 / 9.6 / 11.6 | 0.17 | 6.2 | 4.50 | 5.44 | 1.80 |
| E0 | prefetch | 109,687 | 5.8 | 9.2 / 9.7 / 11.1 | 0.17 (hidden after the first) | 6.2 | 4.89 | 5.84 | 1.80 |
| max | memmap | 42,395 | 15.2 | 20.7 / 22.6 / 122.5 | – | 16.2 | 3.84 | 5.79 | 1.91 |
| max | preload | 48,567 | 13.3 | 20.7 / 21.3 / 21.8 | 0.19 | 13.9 | 4.33 | 5.28 | 1.93 |
| max | prefetch | 48,707 | 13.2 | 20.8 / 21.5 / 22.6 | 0.19 (hidden after the first) | 14.0 | 4.95 | 5.90 | 1.93 |

Readings (pilot only; one draw of days):
- A chunked shuffle of 8 days removes the bottleneck of the global shuffle: 37–53 times the
  global-shuffle throughput of the table above (2,033 and 1,425 samples/s).
- Every strategy reads each byte once from disk (process reads equal the 24 days' files). The
  memmap strategy loses 30 % (E0) and 13 % (max) to first-touch page faults, which show in its
  p99 latency, not in more I/O.
- Loading a chunk costs about 3 % of consuming it, at 4 GB/s or more. Prefetching hides that 3 %
  after the first chunk (wait 0 s); data-only it gains 0.3–1.6 % over `preload`.
- Memory pressure stayed normal and swap did not grow in any setting. The footprint of about
  3.8 GB without any chunk is the index and the epoch's points; a chunk of 8 days adds 0.6 GB
  (`preload`) or 1.2 GB (`prefetch`).
- Load and consume time both grow linearly with the number of days in a chunk, so their ratio
  does not depend on `C`. What a larger `C` can change is the reading cost per batch, because a
  batch then spans more days (warm reads above: 9.6 ms from 1 day, 18.4 ms from 452 days for E0),
  and the memmap page cache once a chunk approaches the free memory.

## C. Validity review (2026-12-13)

No look-ahead in any batch value, nothing critical; 5 warnings and 6 suggestions, handled as follows.

| Finding | Resolution |
|---|---|
| W1 `read()` served any row, also one whose window crosses a hole | Fixed: a row that is not a valid decision point raises (B3); tests for a hole, a segment start, a crossed horizon and a reused block id |
| W2 the AST guard accepted `allow_test=allow_test` from anywhere and `**` arguments | Fixed: the stricter rule of B6, with tests for each bypass |
| W3 the bench re-read warm pages (every setting read the same epoch-0 points) | Fixed: disjoint slices per order, recorded run order and start, `page_cache: not purged` (A6) |
| W4 the label condition of a decision point uses future knowledge of a gap; harmless for metrics, look-ahead by selection for a backtest | Recorded as D20 (phase 8); `evaluation-protocol.md` corrected |
| W5 the bench reads val block ids and label existence without recording it | Fixed: `partitions_read` in the run record (A6) |
| S1 an unset section gave an obscure error in key computation | Fixed: a clear `RunnerError`; `hft.sections.base` is not hashed (it only validates) |
| S2 the offset counted grid positions since 1970, not since midnight | Fixed: since midnight; a stride-7 test (identical for the real 200 ms grid and stride 5) |
| S3 a negative seed passed validation and failed in training | Fixed: `seed ≥ 0` |
| S4 the label cache's horizon and threshold were not checked against the config | Fixed (B4) |
| S5 the embargo formula is not the real guarantee | Wording in B5; a test that every window and horizon stays inside its day |
| S6 the direct-computation test shares the functions under test | Added a value computed by hand with numpy from the five previous days |

The reviewer re-checked the fixes on 2026-12-13: all eleven resolved, no regression, **PASS** for
the data-path measurement. Its three remaining small points are fixed as well: `read()` refuses a
day index outside the split (a negative one used to wrap to the last day), a missing `features`,
`splits` or `labels` section is a `DatasetError`, and the wording of `partitions_read` says that the
val statistics are loaded and checked but neither used nor recorded. After that: 387 fast tests,
the smoke run and the 7 slow real-data tests pass.

## Consequences

- `gpu_loaders.py` is moved to `src/hft/datasets/windows.py` and rewritten; nothing of its logic is
  kept except index-based windows with a stride.
- The pipeline's stage list is unchanged. The stage keys change once (A1): the next `hft run`
  rebuilds `features`, `feature_report`, `label_report` and `labels` with identical values.
- The measurement (A6) runs after the rebuild; its results go into this ADR and inform decisions
  10 and 20 in phase 6.
- The validity-reviewer reviews phase 5 before it is merged.
