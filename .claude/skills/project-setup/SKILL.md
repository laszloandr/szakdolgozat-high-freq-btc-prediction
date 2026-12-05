---
name: project-setup
description: Adopt this framework in a new or existing repository - clarify the use case, decide which pipeline stages apply, choose tools with reasons, scaffold the minimum structure and write the project's CLAUDE.md. Use when starting a data science project, restructuring an existing one, or when the root CLAUDE.md is missing or outdated.
---

# Project setup

The framework in `.claude/` is generic. This procedure produces the project-specific half. Nothing
project-specific is ever written into `.claude/`.

Do the steps in order and stop for the developer's answers; do not fill gaps with assumptions.

## 1. Understand the use case

Ask, briefly:

- What question or decision does the project serve? What is a "result" here?
- What kinds of computation are involved: exploration, statistics, rules, optimisation, simulation or
  backtesting, machine learning? (Several, one, or not yet known.)
- What data exists, where does it come from, how large is it, does it change?
- How will a result be judged? Against what reference?
- What are the limits of the machine (memory, disk, accelerator, time per run)?

## 2. Decide which stages apply

Go through the logical stages — ingestion, quality validation, transformation, algorithm execution,
result generation, evaluation, analysis — and for each say: needed now, later, or not at all. Build
only what is needed now. Record omitted stages in `CLAUDE.md` so their absence is a decision, not a gap.

## 3. Choose the toolchain

For language, environment and dependency management, data handling, storage format, testing,
formatting, and anything else the project needs:

- Prefer what the repository already uses, then what the developer already knows.
- Prefer one tool per concern and the fewest dependencies that meet the requirement.
- Give the reason for each choice in one line, tied to a property of this project (data size,
  hardware, kind of computation). "It is popular" is not a reason.
- No service that must be running for the pipeline to work, unless a stated requirement needs it.

Options per concern, with when each fits and when it does not, are in
[[references/technology-options.md]]. They are illustrations, not a prescribed stack; the default for
every concern is the smallest thing that meets the requirement.

Present the choices as a table and wait for approval.

## 4. Scaffold the minimum

Create only what the chosen stages need. A typical logical layout — names are the project's choice:

```
<code>/
  inputs/        data access
  validation/    data quality rules
  transforms/    transformations and features
  algorithms/    computational logic
  evaluation/    metrics
  analysis/      result inspection and plots
  pipeline/      step declarations, runner, run record
<configuration>/
<tests>/
<notebooks>/
scripts/format   optional hook target: format one file
scripts/check    optional hook target: fast lint + tests
```

Inputs, stored intermediate results and runs live in locations that are excluded from version
control; where exactly is recorded in `CLAUDE.md`. Set `DS_IMMUTABLE_PATHS` for input locations if
the developer wants edits there blocked.

## 5. Write the project's `CLAUDE.md`

At the repository root, from [[references/CLAUDE.md.template]]. Keep it short: facts and pointers.
Longer material goes into project documentation that `CLAUDE.md` links to.

## 6. Prove the path with one thin run

Before broadening, make one small pipeline work end to end: one input, one or two steps, a run record
with every field from `/run-record`, a second execution that reuses the first. Use small or synthetic
data. Then widen step by step.

## Adopting the framework in an existing repository

- Inventory first: for each existing script or notebook, note what it does and which stage it belongs
  to. Do not change anything yet.
- Record known problems in project documentation, each with the evidence, the required behaviour and
  how to verify the fix.
- Move incrementally and in place: one stage at a time, tests first, existing behaviour preserved
  unless a recorded problem says otherwise.
- Parameters found hard-coded become configuration with their current values; changing a value is a
  separate decision.
- Delete dead code rather than carrying it along; version control keeps it.
- Do not reproduce old results as a goal if they were produced with a known defect.

## Checklist

- [ ] Use case, kinds of computation and judging criteria written down
- [ ] Stages needed / deferred / omitted decided
- [ ] Toolchain table approved, each choice with a project-specific reason
- [ ] Only the needed structure scaffolded
- [ ] Root `CLAUDE.md` written; nothing project-specific added to `.claude/`
- [ ] One thin run recorded and reused successfully
