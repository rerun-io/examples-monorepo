#!/usr/bin/env bash
# Dispatch signed `xcodebuild` inside the Mac mini GUI-session Paseo daemon so SSH sessions can reach the
# data-protection signing keychain. Supports either PASEO_WS (explicit workspace id) or --cwd <dir>.
# Usage: scripts/ios/xcodebuild_paseo.sh <project_dir> <derived_dir> <term_name> <xcodebuild args...>
set -euo pipefail
PROJECT_DIR=${1:?project dir}
DERIVED=${2:?derivedDataPath}
TERM_NAME=${3:?terminal name}
shift 3

PASEO="${PASEO_BIN:-$(command -v paseo 2>/dev/null || echo "$HOME/.pixi/bin/paseo")}"
LOG="$DERIVED/xcodebuild.log"
DONE="$DERIVED/xcodebuild.rc"
mkdir -p "$DERIVED"
rm -f "$LOG" "$DONE"

{
  printf '#!/bin/zsh\n'
  printf 'cd %q\n' "$PROJECT_DIR"
  printf 'xcodebuild'
  for arg in "$@"; do
    printf ' %q' "$arg"
  done
  printf ' > %q 2>&1\n' "$LOG"
  printf 'echo $? > %q\n' "$DONE"
} > "$DERIVED/run.sh"
chmod +x "$DERIVED/run.sh"

CREATE_ARGS=(terminal create --name "$TERM_NAME" --json)
if [[ -n "${PASEO_WS:-}" ]]; then
  CREATE_ARGS+=(--workspace "$PASEO_WS")
else
  CREATE_ARGS+=(--cwd "$PROJECT_DIR")
fi

TID=$("$PASEO" "${CREATE_ARGS[@]}" | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
trap '"$PASEO" terminal kill "$TID" >/dev/null 2>&1 || true' EXIT
"$PASEO" terminal send-keys "$TID" "zsh \"$DERIVED/run.sh\"" Enter

TIMEOUT_S=${IOS_XCODEBUILD_TIMEOUT_S:-900}
DEADLINE=$((SECONDS + TIMEOUT_S))
POLL=0
while [[ ! -f "$DONE" ]]; do
  if (( SECONDS >= DEADLINE )); then
    echo "RESULT: timed out after ${TIMEOUT_S}s waiting for Paseo terminal $TID log=$LOG" >&2
    exit 1
  fi
  if (( POLL > 0 && POLL % 10 == 0 )); then
    if ! "$PASEO" terminal list --json 2>/dev/null | grep -Fq "\"$TID\""; then
      echo "RESULT: Paseo terminal $TID exited before writing $DONE log=$LOG" >&2
      exit 1
    fi
  fi
  POLL=$((POLL + 1))
  sleep 2
done
RC=$(cat "$DONE")
if [[ "$RC" != 0 ]]; then
  grep -E "error:|duplicate symbol|BUILD FAILED|Undefined" "$LOG" | sort | uniq -c | sort -rn | head -30 || true
  echo "RESULT: build failed rc=$RC log=$LOG" >&2
  exit 1
fi
