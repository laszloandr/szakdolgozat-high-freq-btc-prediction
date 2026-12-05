---
name: data-input
description: Structured, configurable access to input data and developer-defined data quality validation. Use when adding or changing a data source, a loader, an input filter or period, or a data quality check.
---

# Data input and quality validation

## Ingestion

- Algorithms and transformations do not know where data comes from or how it is stored. They receive
  data from an access layer through a stable interface.
- Source, relevant period, filtering conditions and other input parameters are configuration.
  Changing them does not touch processing logic.
- The access layer returns, alongside the data, what identifies its version, so the run can record an
  input reference (`/run-record`).
- Input data is immutable once obtained. New data is a new version.
- Data fetched from an external service is stored locally before use, so a run does not depend on the
  service answering the same way twice.
- Respect the machine: read only what a step needs; do not load a whole dataset when a part suffices.
- Adding a source means adding one access component, not changing its consumers.

## Quality validation

Validation rules are defined by the developer for the use case. Typical categories: schema
compatibility, missing values, duplicates, completeness, domain-specific constraints.

The framework's part is the mechanism:

- **Execute** rules before or during pipeline execution, as a step or inside the access layer.
- **Record** every rule's outcome in the run record: rule, what was checked, result, affected count
  or examples.
- **Severity is configurable** per rule: warn and continue, or fail the run.

Rules:

- Do not invent thresholds. If a rule needs a threshold and none is given, ask; do not pick a number
  that merely looks reasonable.
- A rule is a named, individually testable function.
- Validation never silently modifies data. Repair, if wanted, is an explicit transformation.
- A failed check with "fail" severity stops dependants and is reported with the rule name.
- Warnings are visible in the run summary, not buried in logs.

## Checklist

- [ ] Consumers unchanged when the source or storage changes
- [ ] Source, period and filters come from configuration
- [ ] Input reference with version identity available to the run
- [ ] Each rule named, tested and given a configured severity
- [ ] Outcomes recorded in the run record
- [ ] No threshold introduced without the developer's decision
