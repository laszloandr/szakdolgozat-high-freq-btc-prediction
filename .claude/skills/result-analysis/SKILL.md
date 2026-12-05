---
name: result-analysis
description: Detailed inspection and visualisation of a run's results, as distinct from aggregated metric tracking. Use when creating plots, tables, reports or drill-down views, or when asked to explain why a run performed as it did.
---

# Result analysis and visualisation

Two different things:

| | Metric tracking | Result analysis |
|---|---|---|
| Question | Which run is better? | Why does this run look the way it does? |
| Granularity | A few aggregated values per run | The underlying results, at whatever level explains them |
| Lives in | The run record (`/evaluation`) | Analysis functions, reports and notebooks |

## What analysis must be able to do

- Inspect intermediate and final datasets of a run.
- Link algorithm outputs back to the input observations they were produced for, through the
  identifiers the results carry (`/algorithm`).
- Filter, group and aggregate results along the dimensions that matter for the question.
- Apply statistical analysis to results, not only display them.
- Compare results across runs at the level of individual observations or segments, not only through
  aggregated metrics: which cases changed, and in which direction.
- Produce static output (figures and tables that are stored and can go into a report) and
  interactive output (for exploring). Which one fits is decided by the use.
- When actual outcomes become available after a run, join them to the predictions or decisions that
  run stored, and evaluate again. The outcomes and the new evaluation are stored as additions that
  reference the original run; the run itself is not changed (`/run-record`).

## Rules

- Analysis works from a run's stored artifacts. It does not recompute pipeline steps, and it never
  changes a run.
- Choose the granularity that fits the question: individual records, segments, time periods, error
  cases, sensitivity to a parameter. Ask what the developer needs to understand before building views.
- Plotting and tabulation that will be reused are functions in the code base; notebooks and reports
  call them. A one-off look stays in a notebook.
- Every figure or table states which run it shows.
- Keep outputs light enough to open: aggregate or sample before plotting large results, and say that
  you did.
- Generated reports and figures that are worth keeping are artifacts of the run they describe.
- Do not introduce a dashboard or web application unless there is a requirement static output and
  notebooks cannot meet.

## Checklist

- [ ] Reads stored artifacts of an identified run; recomputes nothing
- [ ] Outputs can be traced to input observations; cross-run comparison works below the aggregate level
- [ ] Granularity chosen for the question asked
- [ ] Reusable views are tested functions, not notebook cells
- [ ] Output labelled with the run and any aggregation or sampling applied
