---
name: catchup
description: Summarize repository state and recent runs for a returning session. Use when resuming work after a break.
---

# Catchup

Run and summarize:

1. `git log --oneline -20`, `git status`, `git diff --stat`, `git branch --show-current`
2. The project's `CLAUDE.md`, if not already read
3. The most recent runs, using the project's way of listing them (see `CLAUDE.md`)
4. The project's fast check, if one is defined

Answer in at most 6 bullets:

- **Branch** and whether it is ahead of the main branch
- **Recent work:** theme of the last commits
- **Uncommitted:** what is dirty and in which area
- **Recent runs:** last successful run, last failed run and the step it failed at
- **Checks:** passing or what fails
- **Suggested next step**

If nothing changed, say so. Do not pad.
