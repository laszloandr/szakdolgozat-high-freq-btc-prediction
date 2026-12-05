# Technology options

Illustrative, not prescriptive. For each concern: start with the first row, move down only when the
stated condition is true for this project. Prefer what the repository already depends on. Verify a
tool's current capabilities in its documentation before recommending it; do not rely on memory.

## Pipeline execution

| Option | Fits when | Does not fit when |
|---|---|---|
| Plain functions plus a small runner in the project | Default. A handful of steps, one machine, the developer starts runs by hand | The dependency graph or the bookkeeping grows until the runner itself needs significant maintenance |
| A pipeline framework that runs in-process (for example Kedro) | Many steps and datasets, and declaring them centrally would remove real duplication | A few steps; the framework's conventions would outweigh the project's own code |
| A workflow orchestrator (for example Prefect, Dagster) | Runs must start on a schedule or unattended, need retries across failures, or span machines | Runs are started interactively on one machine — which is the default assumption here |

## Run tracking

| Option | Fits when | Does not fit when |
|---|---|---|
| One directory per run with a machine-readable record | Default. Needs nothing installed; easy to inspect, diff and back up | Comparing many runs by reading files becomes the bottleneck |
| A local metadata index over the run directories (for example SQLite or DuckDB) | Runs need to be queried or filtered by configuration and metrics | A few dozen runs that are compared pairwise |
| A tracking tool (for example MLflow Tracking, used locally) | A browsing and comparison interface is wanted and worth a dependency | It would become a required service, or the project has no use for its model-centred features |

## Analytical processing

| Option | Fits when | Does not fit when |
|---|---|---|
| The dataframe library the project already uses (for example Pandas) | Data fits comfortably in memory and the code already exists | Memory or runtime is the limiting factor |
| A columnar, lazily evaluated engine (for example Polars, DuckDB) | Data is large relative to memory, or queries select a small part of large files | Small data, where a second engine only adds a dependency |

Use one engine per project where possible. A second one needs a stated reason.

## Storage

| Option | Fits when | Does not fit when |
|---|---|---|
| Columnar files (for example Parquet) | Tabular inputs, intermediate results and results; partial reads matter | Many small transactional updates |
| An embedded database (for example SQLite, DuckDB) | Results are queried in many ways, or records are updated and looked up by key | Large append-only datasets that are read in bulk |

## Data validation

| Option | Fits when | Does not fit when |
|---|---|---|
| Plain validation functions | Default. A modest number of rules; full control over how outcomes are recorded | Many datasets with rich schemas, where hand-written checks repeat themselves |
| A schema validation library (for example Pandera) | Declarative schemas would replace many repetitive checks | Few rules, or rules that are mostly cross-dataset and domain-specific |

## Configuration

| Option | Fits when | Does not fit when |
|---|---|---|
| Structured files (for example YAML or TOML) read into typed, validated objects (for example dataclasses or Pydantic) | Default. Errors surface before work starts | — |
| A configuration composition framework (for example Hydra) | Many configurations share parts and are combined systematically, for example in sweeps | A few configuration files; composition rules would be harder to follow than the files |

## Visualisation and analysis

| Option | Fits when | Does not fit when |
|---|---|---|
| Static plotting (for example Matplotlib) | Figures stored with a run and used in reports | Exploration that needs zooming and hovering |
| Interactive plotting (for example Plotly) | Exploring detailed results | Output must stay small and render anywhere |
| Notebooks (for example Jupyter) | Exploration and interactive analysis | Producing results that are relied on |
| A small local application (for example Streamlit) | The same interactive view is used repeatedly and notebooks have become awkward for it | One-off analysis; it adds a process to run and code to maintain |

## Baseline tooling

Testing (for example pytest), dependency and environment management with a lock file (for example
uv), and version control (Git) are assumed in some form by the rules; which tools provide them is
recorded in the project's `CLAUDE.md`.
