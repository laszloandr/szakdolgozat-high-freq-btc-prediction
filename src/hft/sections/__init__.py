"""Config section models, one module per section (ADR 0005 A1).

A stage's cache key covers the source of the module that defines each section it declares
(`hft.runner.cache.code_modules`). Keeping every section in its own module means that adding or
changing one section never changes the keys of stages that do not declare it. `hft.config` only
aggregates the sections, loads and validates the file; no stage hashes it.

A section module imports nothing from `hft.config` (no cycle).
"""
