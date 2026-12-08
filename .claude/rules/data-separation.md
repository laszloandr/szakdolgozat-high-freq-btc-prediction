# Data separation for decisions

- Keep two things apart:
  - **descriptive diagnostics**, which describe the data: coverage, quality, structural changes;
  - **modelling decisions**, which shape the model.
- A diagnostic may run on the full dataset. What it finds is documented; it is not the evidence for a
  modelling decision.
- A value **chosen once from data** that shapes the model comes from the **training data only**.
  Examples: feature selection, the choice of transformation or rescaling, fitted normalisation
  parameters and their safeguards (such as floors), label thresholds, hyper-parameters, and the
  handling of structural changes.
- A **causal online statistic** is different. Example: a rolling mean that, at each point, uses only
  observations available before that point, as a live system would. It is part of the
  transformation, not a fit. It is computed the same way on every partition, using whatever earlier
  data exists at that point. Its configuration (window length, floors) is still chosen from training
  data only.
- Modelling choices of either kind are compared on the **validation data**. The **test data** is read once, for the final
  evaluation of a frozen configuration.
- When a full-data diagnostic shows something that calls for a modelling choice, the evidence for
  that choice is recomputed on training data and the choice is judged on validation data.
- Code that produces evidence for a modelling decision records which partitions it read, and fails if
  it read validation or test data.
- If the data has known structural changes, design the partitions on purpose:
  - training covers the conditions the model must handle;
  - validation and test represent the conditions the result is claimed for.

  State the choice and the reason.
- When it is unclear whether a computation is a diagnostic or a decision input, treat it as a
  decision input.
