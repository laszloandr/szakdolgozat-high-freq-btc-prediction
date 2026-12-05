#!/usr/bin/env bash
# PreToolUse hook for Write/Edit/NotebookEdit.
# Blocks edits under any path listed in DS_IMMUTABLE_PATHS (colon-separated; absolute, or relative to
# the project root). No-op when the variable is unset. Exit 2 = block; stderr is shown to Claude.

[ -z "$DS_IMMUTABLE_PATHS" ] && exit 0

PAYLOAD=$(cat)
extract() { printf '%s' "$PAYLOAD" | sed -n 's/.*"'"$1"'"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1; }
FILE=$(extract file_path)
[ -z "$FILE" ] && FILE=$(extract notebook_path)
[ -z "$FILE" ] && exit 0

ROOT="${CLAUDE_PROJECT_DIR:-$(pwd)}"
case "$FILE" in /*) ;; *) FILE="$ROOT/$FILE" ;; esac

IFS=':' read -r -a PATHS <<< "$DS_IMMUTABLE_PATHS"
for p in "${PATHS[@]}"; do
  [ -z "$p" ] && continue
  case "$p" in /*) ;; *) p="$ROOT/$p" ;; esac
  p="${p%/}"
  case "$FILE" in
    "$p"|"$p"/*)
      echo "BLOCKED: $p is declared immutable (DS_IMMUTABLE_PATHS). Inputs are changed by producing a new version, not by editing in place." >&2
      exit 2
      ;;
  esac
done

exit 0
