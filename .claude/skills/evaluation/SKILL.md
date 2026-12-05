---
name: evaluation
description: Defining, calculating, recording and comparing evaluation metrics, and data separation for supervised learning. Use when adding or changing a metric, an evaluation step, a train/validation/test strategy, or when reporting or comparing performance.
---

# Evaluation and metrics

There is no universal metric set. What to measure follows from the kind of algorithm and from the
analytical or business objective. The framework standardises the mechanism, not the metrics.

## Mechanism

- A metric is a named function of results (and, where applicable, reference values), individually
  testable.
- Which metrics a run computes is configuration.
- Metric values are stored in the run record in one consistent shape — name, value, and what they
  were computed on (population, subset, period) — so runs can be compared (`/run-record`).
- Works equally for machine learning metrics and for statistical, financial, operational or
  domain-specific ones.
- A metric that cannot be computed (empty population, undefined value) is recorded as such, not as
  zero.

## Rules

- Do not add metrics the developer did not ask for as if they were requirements; propose them.
- State what a metric is compared against. A value without a reference point (a simple alternative,
  a previous run, a target) is hard to interpret; ask which reference applies to the use case.
- Aggregated metrics are for comparing runs. Understanding *why* is `/result-analysis`.
- Do not report a figure without saying which run produced it.
- Treat metric values as estimates. Before calling one run better than another, consider how much
  the metric varies for reasons unrelated to the change (sample size, dependent observations,
  randomness in the computation) and say so when a difference is within that variation. Where the
  use case warrants it, quantify the uncertainty; which method is appropriate is the developer's call.

## Data separation (supervised learning only)

When a model is fitted and its performance is estimated:

- Model development, hyper-parameter selection and final performance evaluation use data separated
  appropriately for the data's structure. Ordering in time, groups or repeated entities usually rule
  out a random split.
- Nothing is selected, tuned or fitted on the data used for the final performance figure.
- The separation is defined in configuration and recorded with the run.
- Fitted preprocessing follows the same separation (`/transform`).

Which strategy is appropriate is a decision for the use case. Explain the options and their
consequences; let the developer choose.

## Checklist

- [ ] Metrics named, tested and selected by configuration
- [ ] Values recorded per run in the common shape, with the population they refer to
- [ ] Reference point stated
- [ ] If supervised: separation appropriate to the data, configured and recorded; final evaluation
      data not used for any choice
