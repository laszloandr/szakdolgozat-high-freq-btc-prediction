---
name: plan
description: Plan a change before implementing. Use when asked to plan or design something, and for any task that touches more than three files or changes a pipeline's structure.
---

# Implementation plan

Do not edit code before the developer approves the plan.

## Step 1 — Understand

Restate the request. Name the requirement being served. Flag ambiguity, and list decisions that
belong to the developer (parameter values, thresholds, metrics, validation rules, tool choices).

## Step 2 — Read

The project's `CLAUDE.md`, the documentation it points to, and only the code the task touches.

## Step 3 — Write the plan

```
## Plan: {title}

### Goal
{1–2 sentences, including the requirement this serves}

### Approach
{2–3 sentences. If this adds a dependency, service or abstraction: which requirement needs it, and
what the simpler alternative would cost.}

### Changes
| File | Action | Description |
|------|--------|-------------|

### Pipeline impact
{Steps added or changed; effect on reuse of stored results; effect on existing runs' comparability.}

### Configuration
{New or changed settings. Values the developer must choose.}

### Tests
{Concrete cases, written first.}

### Decisions needed
{Open questions with options and consequences.}
```

## Step 4 — Wait for approval

## Step 5 — Execute

Tests first, then code, in small increments; run the project's fast check after each. If the plan
turns out wrong, stop and revise it.

## When planning is overkill

Single-file tweaks, typos, adding a missing test, pure exploration.
