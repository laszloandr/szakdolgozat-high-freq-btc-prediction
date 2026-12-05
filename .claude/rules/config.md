# Configuration

- Execution-specific settings are separate from implementation logic: data sources and periods,
  filters, transformation parameters, algorithm parameters and hyper-parameters, which metrics to
  compute, output locations, execution options.
- Changing any of those must not require editing processing code.
- Do not externalise everything. A constant that is part of how an implementation works, and that
  nobody would vary between runs, stays in the code next to its use.
- Configuration is structured and validated where that pays off; an invalid configuration fails
  before any expensive work starts.
- The effective configuration is stored with the run that used it.
- Configuration values belong to the developer. Suggest a value with the reasoning behind it; do not
  change one unasked.
- Secrets and credentials are never configuration files.
