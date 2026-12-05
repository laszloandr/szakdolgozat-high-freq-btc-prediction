---
name: run-record
description: Run identity, run tracking, artifact management and reproducibility. Use when creating or changing how runs are recorded, stored, listed or compared, when storing or retrieving artifacts, or when asked what produced a result or whether it can be reproduced.
---

# Run record

The run is the central entity. Every tracked execution — a whole pipeline or a single step — is a run
with a unique identifier and a record. This holds whether or not a model is involved.

## What a run records

| Field | Content |
|---|---|
| Run identifier | unique; never reused |
| Pipeline identifier | which pipeline, and which steps were executed |
| Timing | start timestamp, duration |
| Status | overall and per step: succeeded, failed, reused, skipped |
| Input references | each input dataset with what identifies its version (checksum, snapshot id, version tag, or path plus modification data when nothing better exists) |
| Effective configuration | the fully resolved configuration actually used |
| Algorithm parameters | including hyper-parameters, where applicable |
| Metrics | evaluation metrics produced by the run |
| Artifacts | what was generated and where it is |
| Code version | revision identifier and whether there were uncommitted changes |
| Environment | dependency versions (or a lock-file identity), runtime version, platform, hardware where it affects results |
| Seeds | where randomness is used |
| Errors and validation results | failures with the step they occurred in; data quality outcomes |
| Reproducibility gaps | anything that prevents exact reproduction, stated explicitly |

The record is machine-readable. Humans, notebooks and tools read results from it, not from log text.

## Tracked runs and exploration

- A completed run is never modified. Its record and artifacts stay as written; a correction or a
  variation is a new run.
- Experimentation must not endanger completed runs: exploratory executions write to a separate
  scratch location or are recorded as runs marked exploratory, and they never overwrite a tracked
  run's artifacts or stored intermediate results.
- Information that arrives after a run — for example actual outcomes for earlier predictions or
  decisions, or a later re-evaluation — is stored as an addition that references the run, not by
  editing the run (`/result-analysis`).

## Default realisation

Unless the project needs more, use plain files: one directory per run containing the record, the
effective configuration, the log and the run's artifacts. This needs no service and no dependency,
and it is enough for one developer to retrieve, inspect and compare runs.

A tracking tool (MLflow Tracking is one option) is justified when comparing many runs by browsing
files becomes the bottleneck. It is an addition to the record, not a replacement for it, and it is
never a mandatory dependency of the pipeline.

## Retrieve, inspect, compare

The project provides a simple way to:

- list runs with status, time and headline metrics;
- show one run's record;
- compare two runs: configuration differences, input differences, metric differences.

## Artifacts

Artifacts include intermediate datasets, final result datasets, predictions and classifications,
statistical outputs, trained models, fitted preprocessing components, evaluation reports and figures.

- Every artifact is associated with the run that produced it.
- Large inputs are not copied into runs; the run stores a reference to an immutable or versioned
  dataset.
- A reused intermediate result is referenced from the run that reused it, not duplicated.
- Artifacts needed to interpret or re-apply a result (fitted components, parameters) are always kept
  with the run, even when large outputs are stored by reference.
- Storage growth is the developer's to manage: provide a way to see what occupies space and what no
  run references, and delete only on explicit request.

## Reproducibility

What must be reconstructable is defined in `.claude/rules/reproducibility.md`; the fields above are
how a run carries it. When exact reproduction is not possible, the reason goes into
"Reproducibility gaps" in the record, together with what is missing. A run with gaps is still valid
as a run; it is just labelled honestly.

## Checklist

- [ ] Unique run identifier assigned before any work starts
- [ ] All fields above recorded, including on failure
- [ ] Inputs recorded as references with version identity
- [ ] Artifacts linked to the run; nothing large duplicated
- [ ] Reproducibility gaps stated
- [ ] Runs can be listed, shown and compared
- [ ] Completed runs are not modified by later work
