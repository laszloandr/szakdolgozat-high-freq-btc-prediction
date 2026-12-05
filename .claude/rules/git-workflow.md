# Git workflow

- One logical change per commit, with a message that says what changed and why; a fix and its test
  go together. Follow the project's commit convention if it has one.
- Commit before a run that matters, so the run record can point at a clean revision.
- Never commit input data, run outputs, large artifacts, credentials or notebook outputs.
- Never rewrite history or force-push without asking.
