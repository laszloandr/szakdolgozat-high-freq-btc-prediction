# Framework: scope and vocabulary

This is a lightweight, local data science project run by one developer who is also the end user.
The aim is a structured, modular, reproducible and observable workflow — not an MLOps platform.

## Principles

- **KISS and YAGNI.** Do not add a service, dependency, abstraction layer or piece of infrastructure
  unless it solves a requirement that exists today. Name the requirement when proposing one.
- **Local first.** Everything runs on one machine with limited resources.
- **Out of scope unless the project states a requirement for it:** container orchestration,
  distributed computing, microservices, multi-user access control, CI/CD infrastructure, feature
  stores, model registries, model serving, automated retraining, drift detection, centralised
  monitoring, separate deployment environments, data lineage platforms. Never propose one of these
  as a default; if one seems needed, name the requirement and the simpler alternative first.
- **The pipeline run is the central entity**, not the model. Machine learning is optional; never
  assume a project needs training, serving or a model registry.
- **Separation of concerns.** Data access, validation, transformation, algorithm, evaluation and
  analysis are separate, independently runnable and independently testable.
- **Technology-neutral conventions.** These rules and skills describe what must hold. Concrete tools
  are the project's choice, recorded in the project's `CLAUDE.md` with the reason for each. Prefer
  what the project already depends on and what the language provides over a new framework.
- **No invented specifics.** Thresholds, metrics, validation rules, parameter values and split
  boundaries come from the use case and the developer. Propose them with evidence; do not make them up.

## Vocabulary

| Term | Meaning |
|---|---|
| **Pipeline** | A named set of steps with explicit dependencies |
| **Step** | One unit of work with declared inputs, outputs and the configuration it depends on |
| **Run** | One tracked execution of a pipeline or of part of it, with a unique identifier |
| **Run record** | Everything recorded about a run: identity, status, configuration, inputs, metrics, artifacts, environment, errors |
| **Artifact** | Any output a run produces: datasets, predictions, statistics, fitted objects, reports, figures |
| **Input reference** | A pointer to input data plus what identifies its version, instead of a copy |
| **Effective configuration** | The fully resolved configuration a run actually used |

## Logical stages

Ingestion → quality validation → transformation → algorithm execution → result generation →
evaluation → analysis and visualisation. This is a logical structure, not a required sequence: a
project may omit, repeat, branch or run stages independently. Build only the stages the project needs.

## Where project specifics live

Never in `.claude/`. Project purpose, domain rules, tool choices, commands, data descriptions and
parameter values belong in the project's root `CLAUDE.md`, its documentation and its configuration.
