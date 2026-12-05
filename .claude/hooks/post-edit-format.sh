#!/usr/bin/env bash
# PostToolUse hook for Write/Edit. Runs the project's formatter on the edited file, if the project
# provides one at scripts/format. Never fails.

set +e

ROOT="${CLAUDE_PROJECT_DIR:-$(pwd)}"
[ -x "$ROOT/scripts/format" ] || exit 0

PAYLOAD=$(cat)
FILE=$(printf '%s' "$PAYLOAD" | sed -n 's/.*"file_path"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)
[ -z "$FILE" ] && exit 0
[ -f "$FILE" ] || exit 0

(cd "$ROOT" && ./scripts/format "$FILE" >/dev/null 2>&1)
exit 0
