---
name: algorithm
description: Implementing computational logic of any kind - rule-based, statistical, optimisation, simulation or machine learning - so that it is testable, configurable and replaceable. Use when adding, changing or swapping an algorithm or model.
---

# Algorithm execution

"Algorithm" covers rule-based logic, statistical methods, optimisation, simulation and learned models.
The framework treats them alike: configured inputs go in, results come out, and the run records it.

## Requirements for any algorithm

- **Independently testable** on small synthetic input, without the rest of the pipeline.
- **Configurable**: parameters a developer would vary come from configuration.
- **Replaceable**: the pipeline depends on a small common contract (what it receives, what it
  returns), so one algorithm can be swapped for another without redesigning the pipeline.
- **Unaware of storage**: it receives data from upstream steps and returns results; it does not read
  or write files itself.
- **Deterministic given its inputs, configuration and seed**, or the non-determinism is stated.
- Result generation — turning raw algorithm output into the project's result datasets — is explicit,
  and the results are artifacts of the run.
- Results stay traceable to their inputs: each result row carries the identifier of the input
  observation (or entity, period, scenario) it was produced for, so outputs can be joined back to
  inputs and compared across runs (`/result-analysis`).

Keep the common contract minimal. Do not design a class hierarchy in advance; introduce a shared
interface when a second algorithm actually needs to plug into the same place.

## By kind

| Kind | What matters additionally |
|---|---|
| Rule-based | Rules and their parameters are explicit and individually testable; changes to rules are visible in configuration or code review |
| Statistical | Assumptions are stated; estimates come with their uncertainty where the method provides it |
| Optimisation | Objective and constraints are built separately from solving; solver status is checked and recorded; an infeasible or non-optimal outcome is a reported result, not a silent fallback |
| Simulation / backtesting | The simulated conditions (costs, delays, constraints) are explicit configuration; idealised assumptions are labelled |
| Learned model | See below |

## When the algorithm learns from data

Only then:

- Fitting and applying are separate operations; the fitted object is an artifact of the run.
- Preprocessing fitted alongside it is stored and applied consistently (`/transform`).
- Data separation follows `/evaluation`.
- Hyper-parameters are configuration and are recorded with the run.

Do not introduce a training/serving architecture, a model registry or an inference service unless the
use case requires results to be produced separately from where the model was fitted. Say which
requirement, if you propose one.

## Checklist

- [ ] Tested alone on synthetic input, including failure cases
- [ ] Parameters from configuration; seed handled
- [ ] No file or network access inside the algorithm
- [ ] Swappable behind the same step without touching other steps
- [ ] Outcome status (success, infeasible, not converged) recorded
- [ ] Result rows carry the identifiers that link them to input observations
- [ ] If learned: fitted object stored with the run
