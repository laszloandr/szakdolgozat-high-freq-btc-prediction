# Reproducibility and observability

- Every tracked execution is a run with a unique identifier and a run record (`/run-record`).
- A commit and a seed are not enough. Reconstructing a run needs: code version, effective
  configuration, input data version or snapshot, dependency versions, seeds where randomness is used,
  and the artifacts it produced.
- When exact reproduction is not possible, the run record says why and what is missing (uncommitted
  changes, unversioned or mutable input, external service, non-deterministic computation).
- Input data is treated as immutable. A change to input data is a new version, not an edit in place.
- A step that fails records where and why; it does not leave output that looks complete.
- Logs go to the run, not only to the terminal. Results that will be read later are stored in a
  machine-readable form, not recovered from log text.
- Randomness is seeded through configuration; an unseeded source of randomness is a defect.
