---
name: handoff
description: End a session. Bring every doc up to date with this conversation (low-level docs first, then the overviews), then write a catch-up prompt for the next session. Use before continuing the work in another terminal.
---

# Handoff

The developer continues in a new session that sees none of this conversation. First make the repo
docs tell the whole story, then hand over a short prompt.

Optional focus from the developer: $ARGUMENTS

## Step 1: What this session did

From this conversation and the repo (`git log`, `git status`, `git diff --stat`, and the runs the
conversation used, listed the project's way, see `CLAUDE.md`), list:
- the changes: code, configuration, tests and docs;
- the decisions the developer took, with their date and values;
- the runs and their results;
- open questions, and anything only proposed and not yet decided.

Work from what was said and done. Do not invent a decision: a value Claude proposed and the
developer did not accept stays a proposal.

## Step 2: Check and update the docs, low level first

The project's `CLAUDE.md` lists its documentation. Go through it in this order. For each doc,
check every statement this session touched against the code, the configuration and the runs, and
fix what is stale, missing or contradictory. Leave a doc alone if this session did not touch its
subject.

1. **Low level:** decision records (ADRs), and the docs of one area: data contract, storage,
   modelling logic, defects, evaluation rules, file map, and similar. Keep any translations of
   them in step, including local, untracked ones.
2. **Overviews:** the implementation plan (its status list, the phase sections, risks and
   acceptance criteria, and its decision table), then the root `CLAUDE.md` (state, decided and
   open lists, commands), then the developer's notes for the current phase. Change notes for
   other phases only if the developer asks.

Rules:
- Every decision is in its decision record and in the plan's decision table.
- Follow the project's language rules for each doc.
- Keep each doc's own style and structure; do not rewrite what is still true.
- Search for every old value you replace, so no stale copy remains.

Then run the project's fast check. Do not commit: list the changed files and ask whether to commit.

## Step 3: The catch-up prompt

Write a prompt the developer can paste into the next session. Write it in the language the
developer uses in the chat, in a fenced code block, at most about 40 lines:

- **Where we are:** branch, last commit, and whether anything is uncommitted or unmerged.
- **What we did:** the session's results in a few bullets, with decision-record references and
  run ids.
- **Outstanding:** one or two questions or decisions, only the important and relevant ones, each
  with what decides it (a measurement, the developer, a phase plan).
- **Read first:** the 3–5 docs that matter most for catching up, in reading order, each with the
  section that matters.
- **Next step:** what the next session starts with. A new phase or a multi-file change starts with
  a plan (`/plan`) that waits for the developer's approval.
- **Standing rules:** one line pointing to `CLAUDE.md` and the memory; add a rule here only if
  this session introduced it.

End with the prompt. Do not repeat its contents outside the code block.
