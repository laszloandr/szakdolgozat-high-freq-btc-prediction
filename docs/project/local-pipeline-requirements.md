# Pipeline requirements

What the local pipeline must do for the person using it, and what it deliberately does not do. This is
the rationale anchor for the scaffolding described in `.claude/skills/pipeline/SKILL.md`: a design
element that cannot be traced to a requirement here is over-engineering; a requirement here without a
design element is a gap.

**Context.** One developer, one MacBook (Apple Silicon, 24 GB), no other users for the foreseeable
future, nothing deployed, nothing scheduled. The work is research: many runs, most of them discarded,
a few that must be trusted months later.

One person, four hats. They pull in different directions, which is why they are listed separately.

Legend: unmarked = met by the design · **⚠** = met with a named shortfall · **✗** = deliberately not met.

## 1. As researcher — trying things

- R1. Change a parameter and rerun without touching code. → config files; no literals in code
- R2. Rerun only what the change affects; a model tweak does not rebuild features. → stage cache keyed
  by config + inputs
- R3. See inside a stage, not just its output: intermediate arrays, the fitted statistics, the label
  distribution. → stage artifacts under `cache/<stage>/<key>/`, stages are plain functions
- R4. Look at data and results interactively, with plots next to the code that drew them. → notebooks
  as viewers over finished runs and `hft.*` functions
- R5. Compare two runs: what differed in config, what differed in metrics. → `hft runs diff`; MLflow deferred
  (decision 5)
- R6. Try a throwaway idea without it looking like a result. → scratch area; `provisional` flag in the
  manifest
- R7. Know within seconds that a config is wrong, not after an hour. → full config validation before
  any stage starts
- R8. Check a code change end to end in about a minute. → smoke config on synthetic data
- R9. Add a new model or data source without rewriting the pipeline. → `Forecaster` interface, loader
  `DataSpec`
- R10. Redraw a figure without recomputing anything. → reports are built from saved run artefacts

## 2. As operator — running long jobs

- O1. Start a full run with one command and walk away. → `hft run`
- O2. See progress, rate and ETA while it runs. → progress reporting in the stage context
- O3. Know when it finished or failed without watching the terminal. → OS notification, exit code.
  **⚠** the OS notification is deferred (plan §2.3); reopen when a training run exceeds about an hour
- O4. Know at which stage it failed and why. → per-stage status and error summary in the manifest
- O5. Continue a training run after a crash, a closed lid or a reboot. → periodic checkpoints,
  `--resume`. **⚠** resumed training is equivalent, not bit-identical, to an uninterrupted run
- O6. Rerun the same command safely. → idempotent stages; a cache hit does no work
- O7. Never be left with a half-written file that looks complete. → temp directory + rename
- O8. A failed run never replaces the last good one. → `runs/latest` moves only on success
- O9. Two heavy jobs do not fight for memory. → run lock. **⚠** deferred (plan §2.3); reopen when
  two heavy jobs collide
- O10. The machine stays awake for the duration. → `caffeinate` in the documented command
- O11. Disk use stays visible and reclaimable. → `hft runs gc` lists unreferenced caches and runs with
  sizes. **⚠** deferred (plan §2.3); reopen when the disk fills

## 3. As reviewer — trusting a number later

- T1. For any number: which code, which config, which data, which seed produced it. → manifest
  (git sha, dirty flag, resolved config, raw-data manifest hash, environment)
- T2. Same config and seed give the same result. **⚠** on the same device and library versions;
  GPU-backed operations are not guaranteed bit-identical across them, so reproducibility is checked
  within a tolerance
- T3. A complete log exists for every run. → `run.log` + `manifest.json` in the run directory
- T4. No result depends on information from the future. → invariant tests, causal feature and label
  rules, stop-hook
- T5. The test split is used once, on purpose. → loader guard, `eval --final`, test log
- T6. A model's score is never shown without baselines and class distribution. → eval protocol
- T7. A result produced from uncommitted code, a smoke config or a frictionless backtest says so on
  the artefact itself. → `provisional` in the manifest and in the report header
- T8. Raw data cannot be altered after download. → the per-day Parquet store is the immutable input;
  each day's manifest records the archive's etag and sha256. **⚠** the archive zips themselves are
  deleted after verification, so re-converting a day needs a new download

## 4. As developer — and Claude Code working in the repo

- D1. Every piece of logic is testable without real data and without a notebook. → package layout,
  synthetic factories
- D2. Interactive use and full runs share one code path per stage. → one stage function behind CLI,
  `hft run`, notebooks and tests
- D3. Results are readable by a program. → stable JSON files (`manifest.json`, `metrics.json`);
  nobody parses log text
- D4. Editing code during a long run does not change that run. → stages run in one process with code
  imported at start. **⚠** a multi-process sweep started from a dirty tree is not protected; launch
  sweeps from a clean commit (a `git worktree` if work continues meanwhile)
- D5. Fast feedback: lint on save, invariant tests before a task is declared done. → hooks
- D6. Diffs are reviewable. → notebooks committed without outputs; logic in modules
- D7. Moving to another machine later is packaging, not a rewrite. → importable package, `uv.lock`,
  device chosen in one function, all paths from config

## 5. From the machine

- M1. Stay inside a memory budget well below physical RAM. → lazy scans, per-day processing, memmap
  tensors; training holds one chunk of at most 64 train days in RAM (about 5 GB, ADR 0005 A8)
- M2. Use the GPU natively. → PyTorch on MPS, no containers
- M3. Survive sleep and interruptions. → O5, O7
- M4. Keep data out of the repo and out of cloud-synced folders. → data root outside the repo

## 6. Where requirements conflict

| # | Tension | Resolution | Cost |
|---|---|---|---|
| 1 | Fast iteration (R1, R8) ↔ every run fully recorded (T1, T3) | Recording is done by the stage runner for every run, including throwaway ones; it is not a mode | A few files per run; needs `gc` (O11) |
| 2 | Interactive exploration (R3, R4) ↔ one code path, no logic in notebooks (D2) | Stages expose intermediates; notebooks call them | Code does not live in cells; a useful cell must be moved into a module |
| 3 | Edit while a job runs (D4) ↔ provenance (T1) | Single-process runs, dirty flag, clean commit for anything that counts | One `git commit` before a real run |
| 4 | Cache everything (R2) ↔ disk space (O11) | Content-keyed caches plus explicit garbage collection | Occasional manual `gc` |
| 5 | Bit-exact reproducibility (T2) ↔ GPU speed (M2) | Tolerance-based check on the same device | Not bit-identical across devices |
| 6 | Isolation of a container ↔ native GPU and zero ceremony (M2) | No container | Environment is pinned by `uv.lock` only, not by an OS image |
| 7 | Automatic stage graph ↔ no extra tooling | A fixed stage order in a thin runner | Adding a branching DAG means revisiting §7 |

## 7. What is deliberately not built

Each of these solves a problem this project does not have yet. The right-hand column is the condition
under which the decision should be reopened.

| Not built | Why not now | Reopen when |
|---|---|---|
| **Containers** | Nothing is shared or deployed; a container on macOS cannot use the GPU; `uv.lock` already pins the environment | Training moves to a Linux/GPU machine, or someone else must run it |
| **Orchestrator** (Airflow, Dagster, Prefect) | They schedule and monitor recurring jobs across machines; here a person starts each run by hand on one machine | Runs must happen on a schedule or on more than one machine |
| **Pipeline/data-versioning tool** (DVC, Kedro) | The stage runner covers caching and provenance for a fixed stage order in little code | The stage graph branches, or hand-written cache keys start causing stale results |
| **Notebook as pipeline** (papermill, executing `.ipynb`) | A notebook has no stable log, hidden state between cells, poor diffs, and invites a second code path | Never for official runs; notebooks stay viewers |
| **Experiment server / model registry** | `hft runs list/show/diff` over the run directories answers "which run was best" for one user | More than one person, or models are deployed |
| **CI/CD** | No one to protect `main` from; hooks and the smoke config give the feedback | A second contributor, or a remote that others pull from |
| **Scheduler / daemon** | Nothing runs unattended on a calendar | Live data collection or daily retraining starts |
| **Web dashboard** | Generated HTML reports and viewer notebooks cover viewing | A non-technical reader needs access |
| **Live trading or live feed** | Research phase; replay proves batch/online parity (`hft replay` deferred, plan §2.3) | A model passes the final test protocol and the user decides to go live |

**Why not notebooks for the pipeline, in one place.** A notebook run leaves no log, no record of which
cells ran in which order, no config snapshot and no exit status; it cannot be resumed, cached or
compared; and its code cannot be tested or reused. Every one of those is a requirement above (T1, T3,
O4–O6, R2, R5, D1). What notebooks are good at — looking at things — is kept (R4).

## 8. The shape that follows

- A Python package with a CLI: `run` chains the stages and `--from/--to` runs one stage or a
  section; `ingest` and `runs` are separate subcommands.
- A stage runner that owns config validation, cache keys, logging, atomic output and the manifest.
- A run directory per run holding everything needed to explain it, and machine-readable results.
- Shared, content-keyed caches for expensive data stages.
- Configuration files for every value; nothing hard-coded.
- Notebooks as viewers over runs.
- `hft runs list/show/diff` over JSON run records as the index for comparison (MLflow deferred,
  decision 5).

Details: `.claude/skills/pipeline/SKILL.md`.
