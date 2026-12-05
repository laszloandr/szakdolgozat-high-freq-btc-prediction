---
name: transform
description: Modular data transformation and feature engineering. Use when adding or changing a transformation, a derived variable or a feature, or anything that is fitted on data and later applied to other data.
---

# Transformation and feature engineering

- Each transformation is a modular component that can be executed, inspected and rerun on its own.
- Transformation logic is kept apart from algorithm execution where practical, so either can change
  without the other.
- Parameters that a developer would vary are configuration; the rest stays in code.
- Development is iterative: after changing one transformation, only it and what depends on it should
  need to rerun (`/pipeline`, reuse).
- Outputs are inspectable: a developer can look at the result of any transformation without running
  the rest of the pipeline.
- A transformation does not reach around the access layer to read data directly.

## Fitted transformations

Some transformations estimate something from data (scaling statistics, encodings, imputation values,
selected variables, reduced dimensions). For those:

- Fitting and applying are separate operations.
- The fitted state is stored as an artifact of the run that fitted it.
- Wherever the result is used later — evaluation, inference, a later run — the stored fitted state is
  applied. It is not re-estimated on the data it is being applied to.
- What data the state was fitted on is recorded.

When the project includes supervised learning or any out-of-sample evaluation, fit only on the data
designated for fitting (`/evaluation`, data separation).

## Not required by default

A dedicated feature store. Stored step outputs with reuse cover the need for one developer.

## Checklist

- [ ] Runs and tests on its own with small synthetic input
- [ ] Varying parameters come from configuration
- [ ] No direct data access; no algorithm logic mixed in
- [ ] If fitted: fit/apply separated, state stored with the run, fit data recorded
- [ ] Output can be inspected independently
