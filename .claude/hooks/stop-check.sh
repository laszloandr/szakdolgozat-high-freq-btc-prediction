#!/usr/bin/env bash
# Stop hook. If the working tree changed and the project provides scripts/check, run it.
# A failing check exits 2 so Claude continues and fixes it instead of declaring the task done.

ROOT="${CLAUDE_PROJECT_DIR:-$(pwd)}"
[ -x "$ROOT/scripts/check" ] || exit 0

PAYLOAD=$(cat)
# Already continuing because of this hook: do not loop.
printf '%s' "$PAYLOAD" | grep -q '"stop_hook_active"[[:space:]]*:[[:space:]]*true' && exit 0

cd "$ROOT" || exit 0
CHANGED=$( { git diff --name-only; git diff --name-only --staged; git ls-files --others --exclude-standard; } 2>/dev/null | head -n 1)
[ -z "$CHANGED" ] && exit 0

OUT=$(./scripts/check 2>&1)
if [ $? -ne 0 ]; then
  { echo "scripts/check failed. Fix before finishing:"; echo "$OUT" | tail -n 40; } >&2
  exit 2
fi
exit 0
