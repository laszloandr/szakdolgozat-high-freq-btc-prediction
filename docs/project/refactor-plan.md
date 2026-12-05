# Refactoring the existing code

The refactor happens **in place**: move a file into the package with `git mv`, then change it. There
is no frozen copy; git history is the reference (`git show 490027e:<path>` shows any file as it was
before the refactor started).

The existing scripts are reliable for *intent* (architecture, plots, the shape of the pipeline), not
for *behaviour*. Several are wrong in ways that invalidate the published numbers.

- Defects, required behaviour and acceptance tests: `known-defects.md`
- Which existing file becomes which module: `file-map.md`

## Rules

1. **Check before keeping.** Before a function survives into `src/hft/`, check it against
   `known-defects.md`.
2. **Do not try to reproduce the old metrics.** They were produced with look-ahead normalisation and
   invalid labels. A different score after the fix is expected.
3. **One phase per branch and per plan.** Start each phase with `/plan`, end it with green invariant
   tests, a commit, and an updated status table in `known-defects.md`.
4. **Tests first.** Each defect has an acceptance test described in `known-defects.md`; write it, see
   it fail, then change the code.
5. **Literals become config, values unchanged.** When a hard-coded value moves to `configs/`, keep the
   value that the code actually used and say so in the commit. Changing a value is a separate, explicit
   step that the user decides.
6. **Delete dead code** instead of carrying it along (duplicates, `obsolete/`, stray output folders).
   Git keeps it.
7. **Scope discipline.** A newly found defect is added to `known-defects.md` as `open` and reported; it
   is not fixed inside an unrelated phase.
8. The user runs anything that needs lakeapi credentials or takes hours. Prepare the command and the
   expected output; do not start it unasked.

## Phases

| # | Phase | Output | Defects closed |
|---|---|---|---|
| 0 | Scaffold | `pyproject.toml` (uv), ruff, pytest markers; `src/hft/` skeleton with `config.py`, `device.py`, logging; stage runner, run directory, manifest and CLI per `/pipeline`; `configs/smoke.yaml`; `.gitignore`; untrack `results/` and `models/`; delete duplicates | D9, D11 (repo part), D12 (short README) |
| 1 | Ingest | `hft ingest` per `/lob-download`, manifest, quality gate; tested on sample data | D7 |
| 2 | Data contract | schema, gap detection, `LobLoader.scan_book/bars/days`, synthetic factories | D3 (gap part) |
| 3 | Features | causal rolling normalisation, feature cache, perturbation tests | D1 |
| 4 | Labels | raw-mid labels with a time horizon; evidence for the threshold from the train split | D2, D5 |
| 5 | Datasets and splits | `WindowDataset`, split config, embargo validation, test-split guard | D3, D4 |
| 6 | Models | `Forecaster`, registry, baselines, DeepLOB | D8, D10 |
| 7 | Training | `hft train`, seeding, checkpoint/resume, MLflow, early stopping on val | D10 |
| 8 | Eval and backtest | `hft eval`, metrics per day, cost-aware backtest | D6, D13 |
| 9 | Visualisation | `hft.viz` and `hft report` per `/viz` | D11 |
| 10 | Replay | `hft replay`, batch/online parity test | — |
| 11 | Docs | README and docs rewritten for the new layout | D12 |

Phase 0 builds the pipeline scaffolding first, on synthetic data, so every later phase lands as a
stage with logging, manifest and caching already in place. Phases 0–5 produce no model result on
purpose. Do not skip ahead to training to "see a number".

## Phase 0 specifics

- Untrack artefacts without deleting local copies: `git rm -r --cached results models`.
  **DECISION:** ask whether the old checkpoints and HTML reports should be kept under the data root or
  dropped.
- `validation_and_strategy.ipynb` contains download links for a raw and normalised sample. Mention
  them to the user; do not fetch anything automatically.

## Definition of done for a phase

- [ ] Plan approved
- [ ] Acceptance tests from `known-defects.md` exist and pass
- [ ] `uv run ruff check . && uv run pytest -m "not slow" -q` green; smoke run green
- [ ] No pandas/cuDF/CUDA references in `src/`; no values in code
- [ ] Status table updated; new findings recorded
- [ ] Committed with `refactor(<scope>): …` or `fix(<scope>): …`
