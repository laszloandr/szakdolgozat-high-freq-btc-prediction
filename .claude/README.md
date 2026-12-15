# Lightweight data science framework for Claude Code

A project-independent `.claude` directory for local data science work by a single developer:
exploratory analysis, statistics, rule-based algorithms, machine learning, forecasting,
classification, optimisation, simulation and backtesting.

It is a set of working conventions, not a platform. The central entity is the **pipeline run**.
Machine learning is one possible kind of step, not an assumption.

Nothing in this directory names a project, a dataset, a domain or a parameter value, and nothing in
it requires a particular library. Tools appear only as options, in one place
(`skills/project-setup/references/technology-options.md`). If you find yourself adding a specific,
it belongs in the project (see below).

## Contents

| Path | Purpose |
|---|---|
| `rules/` | Short, always-loaded conventions: scope, configuration, reproducibility, data separation, notebooks, testing, git |
| `skills/project-setup` | Adopt the framework in a new or existing repository; tool options and when each fits |
| `skills/pipeline` | Steps, dependencies, partial execution, reuse of intermediate results, execution logging |
| `skills/run-record` | Run identity, tracking, artifacts, reproducibility |
| `skills/data-input` | Data access and data quality validation |
| `skills/transform` | Transformations and feature engineering |
| `skills/algorithm` | Rule-based, statistical, optimisation or learned computation |
| `skills/evaluation` | Metrics: defining, recording, comparing |
| `skills/result-analysis` | Detailed inspection and visualisation of results |
| `skills/plan` | Plan before a multi-file change |
| `agents/validity-reviewer` | Read-only review of methodological validity |
| `commands/catchup` | Re-orient at the start of a session |
| `commands/handoff` | End a session: update the docs, then write a catch-up prompt for the next one |
| `hooks/`, `settings.json` | Optional automation; inert until the project provides the hook targets |

## What the project provides

The framework is generic; the project supplies the specifics, outside this directory:

1. **`CLAUDE.md` at the repository root** — what the project is, the toolchain and its commands,
   which pipeline stages exist, where inputs/runs/configs live, and pointers to project documentation.
2. **Project documentation** (for example under `docs/`) — domain rules, data descriptions, evaluation
   criteria, known issues.
3. **Optional hook targets:**
   - `scripts/format <file>` — formats one file. Called after each edit if present.
   - `scripts/check` — fast verification (lint, fast tests). Called when Claude finishes if present;
     a non-zero exit sends Claude back to fix it.
   - `DS_IMMUTABLE_PATHS` — colon-separated paths Claude must not edit (for example raw input data).

## Out of scope

Multi-user access, deployment, serving infrastructure, governance, distributed execution, and any
always-on service. Add such things in the project when a real requirement appears.
