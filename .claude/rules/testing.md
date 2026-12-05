# Testing

- Every step, transformation, validation rule, metric and algorithm is testable on its own, on small
  in-memory or synthetic data, without the project's real datasets.
- A bug fix starts with a test that reproduces the bug.
- Test behaviour, not implementation details. Include the failure cases: invalid input, empty input,
  violated assumptions.
- Tests that need real data or long computation are marked so the fast suite can exclude them.
- Never weaken, skip or delete a test to make a change pass. If a test encodes a wrong expectation,
  say so and ask.
- Run the project's fast check before declaring work done (the command is in the project's `CLAUDE.md`).
