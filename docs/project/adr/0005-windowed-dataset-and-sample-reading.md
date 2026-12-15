# ADR 0005: The windowed dataset, sample reading and the data-path measurement

- **Status:** accepted, 2026-12-13 (plan approved by the developer on 2026-12-12 and 2026-12-13).
  Implemented in phase 5 on branch `refactor/phase-5-windows`; merged 2026-12-15 (PR #7).
- **Deciders:** the developer (decisions and values), Claude (evidence, design and wording).
- **Related:**
  - `implementation-plan.md` §3, §4 (phase 5) and §6 (decisions 7, 10, 15, 19, 20, 28–32);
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
   stays open until the phase-6 timing. The code is tested with both. **Superseded 2026-12-14:** the
   developer decided `W` = 1500 (ADR 0002 A20); the real config holds 1500.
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
     developer's decision. **Superseded by A8** (the measurement showed exactly that).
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
   - The 8 GB was meant by the developer as a target for the held chunk data, not as a hard limit;
     the code implemented it as a skip limit, as the request worded it ("skipping configurations that
     exceed a safe memory budget"). The skipped settings are listed with the full run below.
8. **Chunked shuffle with explicit preload, 64 days a chunk** (developer, 2026-12-13; amends A5
   and decision 29). Evidence: the full run below.
   - Each training epoch draws a seeded permutation of the train days and cuts it into chunks of
     64 days. A chunk's days are read into RAM before they are used (`preload`). The epoch's training
     points of those days (decision 19, the per-epoch offset unchanged) are shuffled within the
     chunk and read in batches; then the next chunk replaces it.
   - **Remainder** (developer, 2026-12-14): 64 is the largest chunk, not a fixed size. The days are
     split into ⌈n / 64⌉ chunks as evenly as possible, so 452 train days give 8 chunks, 4 of 57 and 4
     of 56 days. Rejected: 7 × 64 and a last chunk of 4 days (about 1 % of the epoch's samples mixed
     from 4 days only); 6 × 64 and a last chunk of 68 (more memory than decided).
   - **Config key** (developer, 2026-12-14): `dataset.train_chunk_days: 64`.
   - Val, test and the backtest keep reading every point in time order (B2); the chunks only
     concern training.
   - No `prefetch`: loading costs 2–3 % of consuming a chunk at every size, and prefetching gained
     at most 1.6 % for twice the chunk memory. A training step that adds model time makes the share
     of loading smaller still.
   - 64 days rather than 8: a batch mixes samples from 64 days instead of 8, for 14 % (E0) and 13 %
     (max) less data-path throughput, about 1 and 2 minutes per epoch. Held chunk data about 4.8 GB
     (E0) or 5.1 GB (max); measured process footprint 8.6 GB with the index and the epoch's points.
     The measured alternative, if training memory beside the model turns out tight in the phase-6
     timing, is 32 days (footprint 6.4 GB, epoch 6.2 / 14.0 minutes); that would again be the
     developer's decision.
   - The chunk size becomes a config value of the `dataset` section (the implementation plan names
     the key and the remainder rule).
   - Holding 64 days in memory goes beyond the earlier machine-limit note "at most one day in
     memory", which was written for processing the order book store; that note is narrowed in
     `CLAUDE.md`.
   - Rejected: the global shuffle (5.3 and 7.6 hours per epoch of the data path, disk-bound);
     chunks read through the memmaps (28–39 % slower for E0, 15–17 % for max, p99 up to 0.2 s, and
     10–14 % of the bytes read twice at 128 days); `prefetch` (above); 8 days (weaker mixing for
     1–2 minutes per epoch); 128 days (`preload` not measured, memmap re-reads).
9. **Batch preparation on several CPU threads; asynchronous preparation in training** (developer,
   2026-12-13; decision 32). The data path uses one of 12 cores (full run below), so parallel batch
   preparation is measured before the model needs it.
   - **Phase 5, data only:** a benchmark with 1, 2, 4 and 8 threads on the A8 path (64 preloaded
     days a chunk), `W` = 100, `B` = 1024, the training stride, inputs E0 and the six-aux input.
     Threads share the preloaded chunk in memory (no copies); one thread prepares whole batches, and
     batches are delivered in their order. Recorded: end-to-end throughput including chunk loads,
     batch latency p50/p95/p99, the consumer's wait for the next batch (queue starvation: how often
     and how long it finds no batch ready), CPU time (user and system) and the cores used, speed-up
     and efficiency against 1 thread, and the memory footprint. Throughput, speed-up and efficiency
     are the scaling signal; starvation is not, in this data-only measurement: the consumer takes
     each batch at once, so it finds batches unready even when the threads scale perfectly (review
     D, W1). Starvation becomes meaningful in phase 6, where the model step is the consumer.
   - Benchmark values (developer, 2026-12-14): `hft bench-threads`, threads 1, 2, 4 and 8 plus an
     inline reference in every repetition (batches computed in the calling thread, without the pool,
     as before A9, so the pool's own cost shows); `queue_depth` 16 (above the largest thread count:
     while the consumer holds one batch, `queue_depth` − 1 are in flight, and fewer than the threads
     leaves some idle; about 256 MB of E0 batches); 2 chunks per setting
     (one chunk switch inside the clock); 3 repetitions, each reading the chunks of epoch 0, 1 or 2.
     Estimated 1–1.5 hours; the developer runs it. Threads come from the standard library's
     `ThreadPoolExecutor`; at most `queue_depth` batches are submitted at once, because its own work
     queue is unbounded. Config validation requires 1 among the thread counts (the reference of
     speed-up and efficiency) and `queue_depth` above the largest one.
   - **If the threads scale poorly**, `read()` is vectorised first: one gather per batch over the
     chunk instead of one call per day, with byte-identical output, then measured again. The
     developer judges "poorly" from the measurement. Multiprocessing comes up only if both fail, and
     then as a new decision. **Superseded 2026-12-14 by A10:** the threads scaled poorly, and the
     rows of a chunk are normalised once instead.
   - **Phase 6, with the model:** the window timing (decision 20) runs with asynchronous batch
     preparation, a bounded queue filled by the producer threads while the main thread runs the
     model step, and also without overlap for comparison. Recorded next to end-to-end throughput:
     batch latency p95/p99, queue starvation, and GPU idle time (the share of wall time in which the
     device waits for the next batch; the phase-6 plan fixes how it is measured on MPS, which runs
     asynchronously). A starvation at each chunk switch is expected (A8: no prefetch) and reported
     on its own.
   - **Phase 7:** the trainer uses the same producer; the run record stores the thread count, the
     queue depth, and per epoch the starvation and the GPU idle time.
   - **Precision and determinism:** every thread runs the same `read()`, float64 inside and float32
     at the end, as now. A batch's content depends only on its position in the epoch, and batches
     reach the model in that order, so the result is byte-identical for every thread count and queue
     depth; a test asserts it (data on CPU; MPS is not fully deterministic, phase 7 risks).
   - The thread count and the queue depth become config values that the developer sets from the
     measurements. **Set 2026-12-15 (developer):** `dataset.threads` 4 and `dataset.queue_depth` 8,
     phase 6's starting values, from run `20261214T232441Z-b26595` (Thread measurement after A10);
     the phase-6 timing confirms or changes them. Validation: `threads` ≥ 0 (0 prepares inline),
     and with threads `queue_depth` above `threads`; both are required, with no code default. The
     `dataset` section enters no stage key, so no cache changes.
   - Excluded: free-threaded Python (the toolchain stays the standard Python 3.14 build, ADR 0004);
     preprocessing on MPS (only the finished float32 batch is copied to the device); a torch
     `DataLoader` with worker processes.
10. **Every row of a chunk normalised once; a batch gathers its windows** (developer, 2026-12-14;
    the step A9 takes when the threads scale poorly, in a better form than planned).
    - **Evidence** (thread measurement and A10 measurements below). The threads scaled poorly at
      `W` = 100: 1.45–1.54× on 2 threads, no gain on 4, slower on 8. Separate processes on the same
      work scaled 1.93× and 3.68× on 2 and 4, threads 1.4× and 1.06×, so the GIL was the limit, not
      memory bandwidth. But splitting a batch by day cost only 20–25 % at `W` = 100 and nothing at
      `W` = 1500 (a 57-day batch against a 1-day batch), so vectorising `read()` across days, as A9
      planned, would have gained little. At `W` = 1500 the threads already scaled (3.4× on 4), and
      the cost was arithmetic: 3.8 thousand samples a second per thread for the six-aux input, about
      2.8 hours of the data path per epoch on one thread. A grid row's model input depends only on
      the row, its day's statistics and, for `mid_return`, the row before it, yet every window
      computed its rows again: at stride 5 a row lies in about W / 5 = 300 windows of an epoch, and
      in 1500 windows of a val pass.
    - **Decision.** `load_chunk` computes every row of the chunk's days once, with the same
      functions, statistics and float64 arithmetic as before, cast to float32, into one read-only
      array per block (`ChunkData`: `level`, `aux`, `y`, `ts`, a per-row valid mask and each day's
      first row). The days are computed on the producer's threads, one day a job, each writing its
      own rows; inline without threads. `read(..., data=chunk)` takes each sample's rows
      `j−W+1 … j` with one fancy index. The per-window reading from the memmaps stays unchanged as
      the reference and as the path of the data-path measurement.
    - **Bitwise the same.** Every value is the same float64 operation on the same element with the
      same day statistics, cast once. Shown by 12 golden digests taken before and after the change
      on the real cache (E0 and the six-aux input, `W` 100 and 1500, batches from a loaded chunk,
      from the memmaps and from val; all equal), by tests over every price and volume
      representation, both auxiliary sets, `W` = 1500, mixed-day, edge and empty batches, and by a
      real-data test at `W` = 1500.
    - **Checks.** A non-finite value inside a valid window fails when the chunk is loaded, naming
      the day; rows outside every valid window (holes, unlabelled ends) may be undefined and are
      never served. A requested row that is not a valid decision point, also one past the day's
      end or negative, still raises (D3), as does a day outside the chunk. A non-finite auxiliary σ
      now fails when the dataset is built, like a zero level σ (B4).
    - **Memory.** The chunk holds float32 rows instead of the raw columns: about 194 bytes a row
      for the six-aux input against 185, about 4.8 GB for 57 days. Loading adds the float64
      temporaries of the days being computed, about 0.5 GB per thread, and the batches in flight add
      283 MB each at `W` = 1500 (`B` = 1024, six aux). Measured peaks below.
    - **Evaluation (phase 7).** Val and test passes read every point in time order; they will go
      through chunks of consecutive days with the same mechanism (planned, built in phase 7).
    - `W` = 1500 is the main case of the measurements; the developer decided it for the ablation
      on the same day (decision 20, ADR 0002 A20).
    - Rejected: vectorising the per-window path across days (A9's plan; 20–25 % at `W` = 100,
      nothing at 1500, and a batch-sized float64 working set of about 1.5 GB per thread at 1500);
      worker processes (each would need its own chunk or shared memory; decision 32 keeps threads).
    - **Separation of concerns (developer, 2026-12-15).** `W` = 1500 is the preferred modelling
      configuration and the primary benchmark case, not an architectural requirement: changing `W`
      must not change the row-level preprocessing or the persistent caches. The responsibilities,
      as functions of the existing modules, with no new classes:
      - persistent storage: the `features` and `labels` stages (raw rows, labels, per-day
        statistics, metadata); their keys cover no `dataset` value;
      - row preprocessing: `WindowDataset._normalise_rows`, the one place that turns cache rows
        into model input, used by both reading paths; it depends on the input configuration
        (`price`, `volume`, `aux`, `sigma_floor`) and the statistics only;
      - the in-memory chunk: `load_chunk` → `ChunkData`, row-level arrays, labels, timestamps and
        day boundaries; its one window-dependent field is `valid`, the sampler's points marked on
        the rows, built in a second step with the window checks (`_check_windows`);
      - the sampler: `_index`, `eval_points`, `train_offset`, `train_points`, `chunk_plan`,
        `train_chunks` (window, stride, offsets, chunks, shuffles, split order);
      - batch reading and production: `read`/`_gather` (window extraction), `hft.datasets.producer`
        (threads, order, queue; asynchronous with the model in phases 6–7);
      - the model and training loop (phases 6–7) see only `Batch`.
      A test loads the same days with three windows, strides and chunk sizes and finds every
      row-level array bitwise equal and only `valid` different (section F).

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
   the level block; per column with its floor for the auxiliary block) and casts to float32. From
   a loaded chunk the same values are computed once per row and only gathered (A10). A
   non-finite value in a valid window raises, and so does a requested row that is not a valid
   decision point (a caller that builds its own rows cannot read across a gap). Plain numpy, no torch `DataLoader` or worker
   processes until a measurement calls for them. Threads for batch preparation: A9.
4. **Checks when a dataset is built.** The warm-up split is refused (statistics only); the test
   split needs `allow_test=True`; the label cache must name this feature cache in its
   `_stage.json`, have the horizon and threshold of the `labels` config, the same grid and, per
   day, the same number of points and the same first `ts`; a zero or non-finite level σ fails (decision 15), and so does a non-finite auxiliary σ (A10); the days on which a floor binds are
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

## Chunked shuffle, full run (2026-12-13, run `20261213T161931Z-b26d32`)

The A7 matrix at commit `328c0d3` (clean tree, not provisional). The developer stopped it after
repetition 0 (30 settings, 6 of them skipped by the budget) and 3 settings of repetition 1; status
`aborted`, 4,500 s. Each setting read 3 chunks (24, 48, 96, 192 or 384 train days) and started with
0 % of its files resident. Memory pressure stayed normal (level 1) and no swap-out happened in any
setting.

Samples/s and the estimated epoch of the data path (minutes), repetition 0:

| `C` (days) | E0 memmap | E0 preload | E0 prefetch | max memmap | max preload | max prefetch |
|---|---|---|---|---|---|---|
| 8 | 83,075 (7.8) | 110,822 (5.8) | 111,219 (5.8) | 42,292 (15.3) | 48,710 (13.2) | 48,742 (13.2) |
| 16 | 80,318 (8.0) | 106,386 (6.1) | 108,044 (5.9) | 41,959 (15.4) | 48,296 (13.4) | 48,074 (13.4) |
| 32 | 74,861 (8.6) | 103,705 (6.2) | 103,762 (6.2) | 40,197 (16.0) | 46,032 (14.0) | 46,312 (13.9) |
| 64 | 68,382 (9.4) | 95,249 (6.8) | skipped (9.6 GB) | 36,242 (17.8) | 42,442 (15.2) | skipped (10.2 GB) |
| 128 | 57,543 (11.2) | skipped (9.6 GB) | skipped (19.1 GB) | 30,792 (20.9) | skipped (10.2 GB) | skipped (20.5 GB) |

Detail for selected settings (per chunk means; footprint = lifetime maximum physical footprint):

| `C` | Input | Strategy | Batch p50 / p99 (ms) | Load / consume per chunk (s) | Footprint (GB) | Peak RSS (GB) | Process disk read (GB) |
|---|---|---|---|---|---|---|---|
| 8 | E0 | memmap | 8.9 / 116.6 | – / 8.3 | 3.82 | 6.38 | 1.78 |
| 8 | E0 | preload | 9.0 / 9.7 | 0.16 / 6.0 | 4.29 | 5.24 | 1.80 |
| 32 | E0 | preload | 9.6 / 10.4 | 0.64 / 25.8 | 6.41 | 7.20 | 7.20 |
| 32 | E0 | prefetch | 9.6 / 12.8 | 0.69 / 26.2 | 8.80 | 9.50 | 7.20 |
| 64 | E0 | memmap | 10.6 / 159.2 | – / 80.1 | 4.18 | 14.64 | 14.89 |
| 64 | E0 | preload | 10.4 / 13.4 | 1.34 / 56.2 | 8.60 | 9.15 | 14.40 |
| 64 | max | memmap | 23.7 / 167.8 | – / 151.2 | 4.69 | 15.34 | 16.15 |
| 64 | max | preload | 23.6 / 28.2 | 1.55 / 127.6 | 8.50 | 9.02 | 15.42 |
| 128 | E0 | memmap | 12.4 / 189.8 | – / 190.5 | 4.40 | 14.71 | 31.56 |
| 128 | max | memmap | 27.3 / 201.5 | – / 356.0 | 4.37 | 14.94 | 34.88 |

Repetition 1, `C` = 8, E0 (other days): preload 109,549, prefetch 109,540, memmap 78,428
samples/s.

Readings:
- Every chunk size from 8 to 64 days brings the epoch of the data path from 5.3 hours (E0) and
  7.6 hours (max) of the global shuffle down to 6–18 minutes.
- `preload` beats memmap at every chunk size: by 28–39 % for E0 and 15–17 % for max. Memmap's p99
  is 117–202 ms against 10–28 ms; at 128 days it reads 10–14 % more bytes than the days' files
  (31.6 GB for 28.7 GB of E0 data), and its later chunks consume more slowly, because pages are
  evicted from the page cache and read again.
- `prefetch` hides the load completely after the first chunk (wait 0 s) but gains 0–1.6 % over
  `preload`, since a load is 2–3 % of consuming a chunk (about 20 ms per day of E0, 3.7 GB/s).
- Throughput falls with the chunk size because a batch spans more days (E0 `preload` p50 9.0 ms at
  8 days, 10.4 ms at 64): 8 → 64 days costs 14 % (E0) and 13 % (max).
- Footprint is a base of 3.8–4.7 GB (the index and the epoch's points) plus the held chunk data.
  Memmap's peak RSS of up to 15.3 GB counts file pages of the page cache, which the system can drop
  at any time; Activity Monitor shows them as cached files, not as used memory.
- Repeatability: on the pilot's days (`C` = 8, repetition 0) `preload` is within 3 % and memmap
  within 10 % of the pilot; on other days (repetition 1) within 1 % and 6 %. Sizes above 8 days
  have one repetition only.
- The data path is single-threaded numpy: the process used one of 12 cores (99 % in `ps` during
  the run; CPU time is not recorded per setting).

## Thread measurement (2026-12-14, run `20261214T163504Z-576a6f`)

`hft bench-threads` on the code before A10 (`b261ada`): A9's settings, `W` = 100, `B` = 1024, two
chunks of epoch 0, 1 and 2 per setting (2 × 57 days, about 9.76 million samples), 30 settings, all
succeeded. Within a repetition every setting read the same samples in the same order
(`order_sha256`). Ranges over the three repetitions:

| Input | Setting | Samples/s | Speed-up vs 1 thread | Efficiency | Cores | Batch p99 (ms) | Epoch (min) |
|---|---|---|---|---|---|---|---|
| E0 | inline | 94,708–97,062 | 0.99–1.02 | – | 0.98 | 13–16 | 6.6–6.8 |
| E0 | 1 thread | 93,964–97,581 | 1 | 1 | 0.98–0.99 | 13–16 | 6.6–6.9 |
| E0 | 2 threads | 141,294–144,628 | 1.45–1.54 | 0.72–0.77 | 1.77–1.78 | 17–20 | 4.5–4.6 |
| E0 | 4 threads | 137,887–140,441 | 1.44–1.49 | 0.36–0.37 | 2.53–2.54 | 39–40 | 4.6–4.7 |
| E0 | 8 threads | 92,454–93,472 | 0.95–0.99 | 0.12 | 2.83–2.84 | 100–105 | 6.9–7.0 |
| max | inline | 42,881–43,392 | 0.99–1.01 | – | 0.99 | 26–27 | 14.8–15.1 |
| max | 1 thread | 43,010–43,891 | 1 | 1 | 0.99 | 26–27 | 14.7–15.0 |
| max | 2 threads | 64,457–64,936 | 1.48–1.50 | 0.74–0.75 | 1.78 | 34–35 | 9.9–10.0 |
| max | 4 threads | 59,398–61,156 | 1.35–1.41 | 0.34–0.35 | 2.57–2.59 | 87–95 | 10.6–10.9 |
| max | 8 threads | 37,266–37,679 | 0.85–0.88 | 0.11 | 2.92 | 237–246 | 17.1–17.3 |

Readings:
- The pool costs nothing (inline and 1 thread within 2 %); 2 threads give about 1.5×, more threads
  nothing or less, with longer batch latency. Repetitions on other days agree within 3 %.
- A chunk load took 1.1–1.6 s and the consumer waited 1.2–1.8 s at a chunk switch, about 12 s per
  epoch. Footprint 6.6–7.4 GB, memory pressure normal throughout, no swap growth, also at 8
  threads.
- Why the threads stalled (ad-hoc probes, 8 days, 16 samples per day per batch as in production):
  separate processes 45,125 / 87,112 / 166,181 samples/s on 1 / 2 / 4, threads 46,195 / 64,442 /
  49,110, so the GIL was the limit. At `W` = 1500 the same probe gave threads 3,818 / 7,135 /
  12,878 and processes 3,703 / 7,092 / 13,514: there the threads scale and the arithmetic is the
  cost. A 57-day batch took 18.7 / 32.3 ms (E0 / max, `W` = 100) against 14.2 / 25.8 ms for a
  1-day val batch, and 204 / 397 ms against 205 / 386 ms at `W` = 1500 (times include hashing the
  batch). These led to A10.

## A10 measurements (2026-12-14, ad-hoc probes)

Ad-hoc scripts, not tracked runs; the tracked post-A10 numbers come from a new `hft bench-threads`
run (the developer's), on a committed revision. Its `per_chunk_load_s` includes the normalisation
of the chunk's rows, on the pool when there is one, so it is not comparable with run
`20261214T163504Z-576a6f`. Each setting ran in its own process through `produce`: epoch 0's first chunk
(57 days) loaded and normalised, then 300 batches at `W` = 1500 or 2,000 at `W` = 100, `B` = 1024,
`queue_depth` 16, the consumer dropping each batch at once. Base footprint before the load is
2.5 GB (the index of 452 days). Six-aux input unless noted.

| `W` | Threads | Load (s) | Samples/s | Batch p99 (ms) | Peak footprint over base (GB) |
|---|---|---|---|---|---|
| 100 | inline | 6.0 | 546,136 | 2 | 5.09 |
| 100 | 1 | 5.4 | 541,939 | 2 | 5.09 |
| 100 | 2 | 3.1 | 1,064,675 | 2 | 5.47 |
| 100 | 4 | 1.8 | 1,098,673 | 18 | 6.22 |
| 100 | 8 | 2.1 | 2,244,972 | 15 | 7.72 |
| 1500 | inline | 5.3 | 44,634 | 71 | 5.58 |
| 1500 | 1 | 5.4 | 47,610 | 55 | 5.58 |
| 1500 | 2 | 3.2 | 85,816 | 140 | 6.68 |
| 1500 | 4 | 2.4 | 124,858 | 228 | 8.38 |
| 1500 | 8 | 2.3 | 67,571 | 704 | 10.92 |
| 1500, E0 | inline | 2.4 | 89,238 | 15 | 4.91 |
| 1500, E0 | 4 | 1.1 | 138,808 | 469 | 8.71 |

- **Speed.** Against the code before A10: at `W` = 100 inline 43 → 546 thousand samples/s for the
  six-aux input (about 13×); at `W` = 1500 one thread 3.8 → 45–48 thousand (about 12×), four
  threads 12.9 → 125 thousand. An epoch at `W` = 1500 (38.5 million samples) takes about 15 minutes
  of the data path inline and 5.5 minutes on 4 threads, loads included, against 2.8 hours and
  50 minutes before; a val pass (25.3 million points) would take about 9.5 minutes inline instead
  of 1.8 hours. Each run measures 2–12 s, so single numbers carry noise of perhaps 10–20 %; the
  drop at 8 threads for `W` = 1500 is not explained yet (memory bandwidth at 283 MB a batch is
  likely, not shown) and wants the tracked rerun. The tracked rerun below reaches 203 thousand
  samples/s on 8 threads; the drop here was the noise of a short probe.
- **Memory.** The load alone (two batches) peaked 5.58, 5.58, 6.66 and 7.66 GB over the base on
  0, 1, 4 and 8 threads: the chunk's 4.8 GB plus about 0.5 GB of float64 temporaries per thread
  computing a day. The batches add the rest: up to 1.7 GB on 4 threads and 3.3 GB on 8 at
  `W` = 1500. With 4 threads at `W` = 1500 a smaller queue lowered the peak only a little (10.14 GB
  at depth 5, 10.39 at 8, 10.86 at 16, base included), because an instant consumer leaves few
  batches waiting; with the model as consumer (phase 6) up to `queue_depth` batches of 283 MB wait.
  The code before A10 held the raw chunk: 6.6–7.4 GB with its base.
- **Equality.** All 12 golden digests equal (A10).

## Thread measurement after A10 (2026-12-15, run `20261214T232441Z-b26595`)

`hft bench-threads` on the committed code after A10 and section F (`32b7a28`, clean tree): A9's
settings at the decided window, `W` = 1500, `B` = 1024, `queue_depth` 16, two chunks of epoch 0, 1
and 2 per setting (2 × 57 days, 9,726,196 samples), 30 settings, all succeeded, 51 minutes. Within
a repetition and input every setting read the same samples in the same order (`order_sha256`).
"Load" is `per_chunk_load_s`: reading a chunk's days and normalising their rows (A10), on the pool
when there is one; "switch" is the consumer's wait for a chunk's first batch. "Batch p99" is the
time one `read` took on its thread, not the consumer's wait. "Epoch" is the data path of a train
epoch (38,546,602 samples), loads included. Ranges over the three repetitions:

| Input | Threads | Samples/s | Speed-up vs 1 thread | Efficiency | Cores | Batch p99 (ms) | Epoch (min) | Load (s) | Footprint (GB) | Pressure |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | inline | 84,712–85,838 | 0.99–1.01 | – | 0.98 | 12–13 | 7.5–7.6 | 3.2–3.9 | 7.5–7.6 | normal |
| E0 | 1 | 85,203–85,780 | 1 | 1 | 0.98 | 12 | 7.5 | 3.2–4.1 | 7.5–7.6 | normal |
| E0 | 2 | 160,725–167,787 | 1.89–1.97 | 0.94–0.98 | 1.94–1.95 | 12–13 | 3.8–4.0 | 1.8–3.1 | 8.4–8.9 | normal |
| E0 | 4 | 245,768–247,412 | 2.87–2.90 | 0.72–0.73 | 3.81–3.83 | 17–20 | 2.6 | 1.4–2.6 | 10.0–11.1 | warning 0.8 s in 1 of 3 |
| E0 | 8 | 237,688–250,266 | 2.79–2.92 | 0.35–0.36 | 6.99–7.22 | 43–94 | 2.6–2.7 | 1.4–2.8 | 13.4–13.7 | warning 0.8–2.2 s in 3 of 3 |
| max | inline | 48,745–48,973 | 1.00–1.01 | – | 0.99 | 21 | 13.1–13.2 | 6.4–7.2 | 8.2–8.3 | normal |
| max | 1 | 48,477–48,902 | 1 | 1 | 0.99 | 21 | 13.1–13.3 | 6.3–7.3 | 8.2–8.3 | normal |
| max | 2 | 94,148–95,359 | 1.94–1.95 | 0.97–0.98 | 1.95 | 21–22 | 6.7–6.8 | 4.0–5.0 | 9.2–9.4 | normal |
| max | 4 | 157,450–159,487 | 3.23–3.26 | 0.81–0.82 | 3.84–3.88 | 27–32 | 4.0–4.1 | 2.5–3.0 | 10.8–11.8 | warning 0.5 s in 1 of 3 |
| max | 8 | 202,194–203,408 | 4.16–4.17 | 0.52 | 7.21–7.27 | 46–74 | 3.2 | 2.1–3.8 | 13.8–14.2 | warning 1.5–3.2 s in 3 of 3 |

Readings:
- **The threads scale now.** Two threads are almost free (efficiency 0.94–0.98), four give 2.9×
  (E0) and 3.2× (six aux). Eight add 28 % for the six-aux input and nothing for E0, and every
  thread's `read` slows down as threads are added (six aux, p50 19 → 23 → 34 ms on 1, 4 and 8):
  the gather copies 283 MB a batch, so memory bandwidth is the likely limit (not shown). The
  machine has 8 performance and 4 efficiency cores, and 8 workers share them with the consumer.
- **Repetitions** on other days agree within 1 % (E0 on 2 threads within 4 %).
- **Against the code before A10**, at `W` = 1500 on one thread 3.8 → 48.8 thousand samples/s for
  the six-aux input (the probe of the thread measurement above, `W` = 100 is not comparable); a
  train epoch's data path takes 13 minutes inline and 4 minutes on 4 threads instead of about
  2.8 hours and 50 minutes.
- **Chunk switches.** Without prefetch (A8) the consumer waits for each load: 6.3–7.3 s inline and
  2.5–3.1 s on 4 threads for the six-aux input, about 54 s and 22 s over the epoch's eight chunks.
- **Memory.** The footprint grows by about 0.5–0.9 GB a thread: 8.2 GB inline, 11.8 GB at most on 4
  threads, 14.2 GB on 8 (six aux). Memory pressure stayed normal on 0–2 threads; it reached
  warning for 0.5–0.8 s in 2 of the 6 four-thread settings and for 0.8–3.2 s in all 6 eight-thread
  settings. Swap grew once, by 243 MB, on 8 threads (E0, repetition 1); never on 0–4 threads. Other
  applications were open (2.0 GB of swap in use and 4.8 GB free at the start).
- **Not measured here: a slow consumer.** The benchmark's consumer drops each batch at once, so
  few finished batches wait. With the model as consumer (phase 6) up to `queue_depth` batches
  wait, 283 MB each for the six-aux input at `W` = 1500: 4.5 GB at depth 16, 2.3 GB at 8, 1.4 GB
  at 5. A queue cannot hide a chunk switch, since a chunk is dropped once its last batch is handed
  out and only then is the next loaded (A8); the depth only covers the jitter between a model step
  and a batch, and the batch times above vary little (p99 within 1.5× of p50 up to 4 threads).
- **What decision 32 still needs.** Whether the data path keeps up with the model, and how the two
  share cores and memory bandwidth (unified memory with MPS), comes from the phase-6 timing.
  Proposal to the developer: 4 threads and `queue_depth` 8 as phase 6's starting values; 2 threads
  if the model consumes less than about 90 thousand samples/s; 8 threads rejected (little or no
  gain, memory pressure in every setting, one swap growth, p99 up to 94 ms). The developer set
  4 threads and depth 8 on 2026-12-15 (A9).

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

## D. Validity review of A8 and A9 (2026-12-14)

The validity-reviewer read the uncommitted A8/A9 change, ran the fast and slow tests and three
small experiments (starvation with a simulated workload, CPU time across threads, seed-stream
collisions). No critical finding. Confirmed: each chunked epoch holds exactly the epoch's training
points, each once, so decision 19 holds; the order is reproducible from (seed, epoch) and the new
seed tags 4 and 5 collide with no existing stream; only train days and the warm-up statistics are
read; batches do not depend on the thread count or the queue depth (no shared mutable state, the
pool drains before a chunk is dropped); precision and the causal z-score are unchanged;
`RUSAGE_SELF` counts every thread (4 threads measured 3.99 cores).

| Finding | Resolution |
|---|---|
| W1 data-only starvation was described as "what the threads cannot keep up with"; an instant consumer finds batches unready even under perfect scaling (simulated: 1/2/4/8 threads, 100/89/70/55 % starved at 1×/2×/4×/7.6× throughput) | Described as no scaling signal (A9, module and metrics text); the log line shows batch p99 instead; tests pin the meaning: an instant consumer starves, a slow one finds the queue full |
| S1 a loaded chunk was writable, though shared by the threads | Read-only, like the memmaps; test |
| S2 a cache file replaced after the index was built would misalign silently | `load_chunk` compares each day's length and first `ts` with the memmap; test |
| S3 "one chunk in memory at a time" was only a counter | Test with weak references: the previous chunk is released before the next load (inline and 4 threads) |
| S4 `partitions_read` omitted the warm-up statistics read for the first train days | Recorded as `warmup` in all three benches |
| S5 an aborted or failed run left a `metrics.json` that looked complete | `status`, `settings_expected`, `settings_done` in `metrics.json`, written in `finally`; test with a failing setting |
| S6 speed-up needs 1 thread; with `queue_depth` = threads one thread idles while the consumer holds a batch | Config requires 1 in `threads` and `queue_depth` > the largest count; tests |
| S7 `Batch.day` was a view of the epoch plan; a consumer that raises between batches keeps the pool and the chunk until garbage collection | `day` copied; the producer's docstring tells the consumer to close the generator (phase 7 trainer); test that the plan is not changed by a write |
| S8 nothing tested the meaning of the wait statistics | Test: a chunk switch waits at least for the chunk's load |

After the fixes: 478 fast and 9 slow tests, the smoke run and the smoke `hft bench-threads` pass.

## E. Validity review of A10 (2026-12-14)

The validity-reviewer read the uncommitted A10 change, ran the fast tests and three experiments of
its own on synthetic days. **PASS**, nothing critical. Confirmed: no served value differs from the
memmap reference (`W` 100 and 1500, every price and volume representation, both auxiliary sets,
days loaded on 4 threads in reverse order, batches of 1, 7 and 257: 0 differences); numpy's
`obi_l10` sum and `log1p` give the same bits for any row count, offset and stride; the load's
finite check fails in exactly the cases where some valid window's reference read fails (1,200
trials, no disagreement); no window or the row before it crosses a day boundary of the concatenated
arrays (`j ≥ W`); statistics, decision row, label and `ts` are unchanged (D1, D14); the threaded
load writes disjoint rows and passes on the first failure. It also ran the 8 real-data slow tests
by mistake (read-only, about 17 s, all passed), which its brief excluded.

| Finding | Resolution |
|---|---|
| W1 the tests for a row past the day's end and a negative row passed without the range guards: neither landed on a valid point of the neighbouring day | Test with rows that land on the neighbouring day's first and last valid point; fails against a mutant without the guards |
| S1 the non-finite test put the value on a decision point; nothing tested a value only inside windows or in the row before a window (`mid_return`) | Both cases added, and a NaN outside every valid window that must not fail; a mutant checking only the decision row fails them |
| S2 the threaded load was tested only on success; duplicate or unsorted days untested | The non-finite and replaced-file tests run inline and on 3 threads; `[3, 1, 1]` loads the same chunk as `[1, 3]` |
| S3 (before A10) a label or block file replaced with the same length would serve an invalid point | `load_chunk` checks that every indexed point is still labelled and usable in the loaded files; test for `y` and `block` |
| S4 `per_chunk_load_s` now includes the normalisation, on the pool; a rerun on an uncommitted tree records a dirty revision | Noted with the A10 measurements; the change is committed before the rerun |

After the fixes: 510 fast and 10 slow tests, the smoke run and the smoke `hft bench-threads` pass.

## F. Separation-of-concerns check (2026-12-15)

The developer asked for the code to be checked against the responsibilities of A10's last item.
Persistent storage, the sampler, the producer and the batch contract already kept to them; the row
computation already used no window. Four points were fixed, outputs bitwise unchanged (the 12
golden digests of A10 equal again, against the code before A10):

| Finding | Resolution |
|---|---|
| V1 the chunk path and the memmap path each assembled the representation and z-score (which statistic and floor for which column) | One function, `_normalise_rows`, used by both; the memmap path normalises each sample's rows `j−W … j` and drops the first |
| V2 the per-day load job mixed row normalisation with window-dependent work (the valid mask, the window check) | Two steps: rows (read, file check, normalise), then windows (`valid`, `_check_windows`); `valid` documented as the chunk's one window-dependent field and kept there, so a batch checks its rows with one lookup (looking them up per day instead would cost about 57 calls a batch) |
| V3 the chunk methods sat inside the sampling section | Their own section of `WindowDataset` |
| V4 the `dataset` section's docstring still called decision 20 open; a module docstring tied the A10 reasoning to `W` = 1500 | Updated; the reasoning is stated for any `W` and stride |

The second step adds about 0.4–0.9 s to a chunk load (`W` = 1500, six aux: 6.2 s inline, 2.8 s on
4 threads); peak memory unchanged.

The validity-reviewer compared the old and the new code on synthetic days (`W` 5–130, every
representation, both auxiliary sets, batches of 1, 7 and 257): 70,368 reference reads and the
chunk loads bitwise equal, and on 120 corrupted days the same outcome or exception in all 130,500
reads. **PASS**, nothing critical; its three suggestions are done: the check that the indexed
points are still labelled and usable moved to the window step (it uses the sampler's index), so
the row step reads nothing window-dependent; the separation test uses windows that all have valid
points, and a second test finds a day's rows the same alone, with other days and on threads (a
mutant that leaves rows outside every valid window unset fails it); a redundant `errstate` left a
test. After them: 512 fast and 10 slow tests, the smoke run and the smoke `hft bench-threads` pass.

## Consequences

- `gpu_loaders.py` is moved to `src/hft/datasets/windows.py` and rewritten; nothing of its logic is
  kept except index-based windows with a stride.
- The pipeline's stage list is unchanged. The stage keys change once (A1): the next `hft run`
  rebuilds `features`, `feature_report`, `label_report` and `labels` with identical values.
- The measurement (A6) runs after the rebuild; its results go into this ADR and inform decisions
  10 and 20 in phase 6.
- The validity-reviewer reviews phase 5 before it is merged.
- A8 changes the training order of `WindowDataset` (chunked shuffle with `preload`); it is
  implemented after its own approved plan, with a test that every epoch still uses each training
  point once per cycle of decision 19.
- A9 adds a thread benchmark to phase 5, asynchronous batch preparation to the phase-6 timing and
  the phase-7 trainer; neither changes a cache key.
- A10 changes what a loaded chunk holds and how a batch is read from it, with bitwise the same
  samples; no cache key, sampling rule or order changes. The thread and queue-depth decisions
  (32) take the post-A10 measurements: the thread benchmark was rerun at `W` = 1500 (run
  `20261214T232441Z-b26595`); the phase-6 timing completes them.
