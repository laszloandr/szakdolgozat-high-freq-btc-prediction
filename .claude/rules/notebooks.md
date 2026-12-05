---
paths:
  - "**/*.ipynb"
  - "notebooks/**"
---

# Notebooks

- Notebooks are welcome for exploratory analysis, hypothesis testing, prototyping, interactive result
  analysis and ad hoc plots.
- A notebook imports and executes the same components the pipeline uses — a step, a transformation,
  an algorithm, a stored run — instead of re-implementing them.
- Prototype freely in cells. Once logic is reused or relied on, it moves into a tested module and the
  cell becomes a call to it; the same logic never lives in both places.
- A result that will be relied on comes from a tracked run, not from a notebook session.
- Notebooks do not write into run or input locations.
- Commit notebooks without outputs.
