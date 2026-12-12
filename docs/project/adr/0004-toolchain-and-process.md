# ADR 0004: Toolchain and process decisions

- **Status:** accepted. Section A records decisions the developer took on 2026-12-05 with the
  implementation plan, written into an ADR on 2026-12-12; section B lists those still open.
- **Deciders:** the developer (decisions), Claude (wording).
- **Related:**
  - `implementation-plan.md` §2.2 (simplifications), §2.3 (deferred items) and §6 (decisions 1–5,
    7, 10, 12);
  - `local-pipeline-requirements.md` (D7, M1, M2, R5);
  - `.claude/rules/framework.md` (KISS, local first);
  - ADR 0001 §9 (the data values decided on the same day).

## Context

ADRs 0001–0003 record the decisions about the data, the features, the labels and the evaluation.
A few earlier decisions shape how the project is built and run rather than what it computes. Until
now they lived only in the implementation plan, which the developer approved as a whole on
2026-12-05, including its §2.2 simplifications and its §2.3 deferrals. This ADR collects them so that
every decision is in an ADR.

## A. Decided (developer, 2026-12-05)

1. **The implementation plan replaces `refactor-plan.md`'s phase table (decision 1).**
   `refactor-plan.md` keeps its rules and its definition of done; the phases, dependencies and
   acceptance criteria are those of `implementation-plan.md`.
2. **Old artifacts (decision 2).** `obsolete/` was renamed `legacy/`. The old `models/`, `results/`
   and stray outputs moved there locally and are ignored by git. Nothing under `legacy/` is imported
   or used as a reference value.
3. **A short README in phase 0 (decision 3)** that says the published metrics are invalid. The full
   documentation follows in phase 10.
4. **Python 3.14 (decision 7, the toolchain part).**
   - Every planned package ships Apple Silicon wheels for it, and it is supported until 2030.
   - The environment is pinned by `uv` and `uv.lock`; no container (requirements D7, M2).
   - `[tool.uv] environments` resolves for macOS arm64 only, because torch ≥ 2.12 ships macOS wheels
     for macOS 14+ only. The line is removed when the project has to run on another platform.
5. **Run tracking without MLflow (decision 5, plan §2.2 and §2.3).**
   - A run is a plain directory with `run.log`, `manifest.json` and `metrics.json`;
     `hft runs list / show / diff` over these JSON files is the comparison index (requirement R5).
   - MLflow is deferred: it is never a mandatory dependency, and one user diffing JSON files covers
     R5. **Reopen** when comparing more than about 20 runs with `runs diff` becomes slow.
   - `events.jsonl` was dropped: it served no listed requirement, and the manifest already holds the
     per-stage status (O4).
6. **No micro-batches and no gradient accumulation (the approved part of decision 10, plan §2.2).**
   They existed for a 4 GB GPU. On unified memory a plain batch is simpler, and the loss bookkeeping
   defect N8 disappears. **Reopen** only when a measured memory limit requires it. The batch size,
   the loss reduction and the learning rate stay open (B).
7. **A fixed, ordered stage list, no DAG** (`local-pipeline-requirements.md` §6, `src/hft/pipeline.py`).
   Stages are appended by the phase that builds them; `hft run --from/--to` runs one stage or a
   section, and cached outputs are reused by key.
8. **Deferred, each with a condition to reopen it (plan §2.3):**

   | Deferred | Reopen when |
   |---|---|
   | `hft replay` (batch/online parity) | a live feed is decided on |
   | `bars()` and trades ingestion | a model needs traded volume (decision 12) |
   | walk-forward evaluation | a single chronological split gives results worth stress-testing |
   | `hft runs gc`, a run lock, an OS notification | the disk fills, two heavy jobs collide, or a training run exceeds about an hour |

## B. Open (developer)

| # | Decision | When |
|---|---|---|
| 4 | forensic check of the old trading result (a permutation test on the March predictions), for the thesis text | optional, any time |
| 10 | batch size, loss reduction and learning rate (recommended: batch 1,024, mean loss, lr 1e-3) | before E0 (phase 6–7 plan) |
| 12 | a trades source for traded volume | when a model needs it; a new source means a new ADR |

## Consequences

- Every numbered decision of `implementation-plan.md` §6 is now recorded in an ADR: 0001–0004.
- `CLAUDE.md`'s toolchain table and "still open" list follow this ADR.
