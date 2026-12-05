---
name: pipeline
description: How pipelines are defined and executed - steps, dependencies, running all or part, inspecting and reusing intermediate results. Use when adding, changing or wiring steps, building or changing the runner, or deciding whether an earlier result may be reused.
---

# Pipeline

A pipeline is an explicit list of steps and the dependencies between them. It is executed locally by
a lightweight runner inside the project. A separate orchestration server is not used unless the
project has a requirement a local runner cannot meet (see "When this is not enough").

## Step

A step is a function plus a declaration:

| Declared | Meaning |
|---|---|
| name | unique within the pipeline |
| inputs | upstream step outputs and/or input references it reads |
| configuration | the parts of the configuration that affect its result |
| outputs | the artifacts it produces |

Rules:

- A step reads only its declared inputs and configuration, and writes only its declared outputs.
- A step does one kind of work (access, validation, transformation, algorithm, evaluation, analysis).
- A step can be run on its own, given its inputs.
- Steps do not set up their own logging, output locations or run bookkeeping; the runner does.

## Dependencies and order

Dependencies are stated explicitly; the execution order follows from them. The logical stages of a
data science project are not a mandatory sequence — steps may be omitted, repeated or branched.

Start with the simplest structure that expresses the project: an ordered list is enough for a linear
pipeline. Introduce a general dependency graph only when the pipeline actually branches.

## What the developer must be able to do

1. Run the whole pipeline.
2. Run one step, or a selected section (from a step, up to a step).
3. Inspect any intermediate result after the fact.
4. Reuse previously generated intermediate results.
5. Rerun downstream steps without repeating expensive upstream work.

## Reuse of intermediate results

A stored result may be reused only when all three still match what produced it:

1. **Input data** — the identity/version of every input.
2. **Relevant configuration** — the parts the step declared, not the whole configuration.
3. **Processing logic** — the code of the step and what it calls.

Derive a reuse key from these three. Guidance:

- Determine the logic component mechanically where possible (for example from the step's source).
  A hand-maintained version marker is cheaper but fails silently when someone forgets to bump it.
- When compatibility cannot be established, recompute. A wasted computation is cheaper than a stale
  result.
- Every reuse is recorded in the run record: which stored result, and under which key.
- A forced recompute option always exists.
- Reused results are referenced, not copied.

## Execution behaviour

- Configuration is validated before the first step runs.
- A step's output becomes visible only when the step succeeded (write elsewhere, then move).
- A failed step stops its dependants; the run record states the failing step and the error.
- Each step's status, duration and reuse decision are recorded.
- Interactive use and full runs call the same step functions; there is one code path per step.

## Logging and observability

The runner produces the execution log; steps add to it through the logger they are given.

- Logged for the pipeline and for every step: start, end, status, duration, errors and warnings.
- Each step also logs the processing statistics that make its behaviour checkable at a glance —
  for example records in and out, records dropped and why, groups or periods covered. Which
  statistics are relevant is decided per step.
- The log is stored with the run and also shown in the terminal.
- Three different things, kept apart:

| | What | Where |
|---|---|---|
| Execution log | What happened technically, in order | Log file of the run |
| Metrics | Analytical measures of the result | Run record (`/evaluation`) |
| Results | The datasets and objects produced | Artifacts of the run (`/run-record`) |

- Nothing that will be read later is available only as log text.
- No centralised logging or monitoring stack; files are sufficient for local execution.

## When this is not enough

Consider a dedicated workflow tool only if one of these is true, and say which:

- runs must start on a schedule or without the developer present;
- work must be spread over several machines;
- the dependency graph has grown beyond what a small local runner expresses clearly.

## Checklist for a new or changed step

- [ ] Inputs, configuration and outputs declared
- [ ] Runs alone, given its inputs; has its own test
- [ ] Running it twice without changes reuses the first result
- [ ] Changing an input, a relevant setting or the code invalidates reuse
- [ ] An interrupted execution leaves nothing that passes as complete
- [ ] Status, duration and processing statistics are logged; status and outputs appear in the run record
