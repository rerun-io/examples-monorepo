#!/bin/zsh
# Dispatch signed `xcodebuild` inside the Mac mini GUI-session Paseo daemon so SSH sessions can reach the
# data-protection signing keychain.
# Usage: scripts/_xcodebuild_paseo.sh <apple_dir> <derived_dir> <term_name> <xcodebuild args...>
set -eu
APPLE=${1:?apple dir}
DERIVED=${2:?derivedDataPath}
TERM_NAME=${3:?terminal name}
shift 3

PASEO="${PASEO_BIN:-$HOME/.pixi/bin/paseo}"
LOG="$DERIVED/xcodebuild.log"
DONE="$DERIVED/xcodebuild.rc"
mkdir -p "$DERIVED"
rm -f "$LOG" "$DONE"

{
  printf '#!/bin/zsh\n'
  printf 'cd %q\n' "$APPLE"
  printf 'xcodebuild'
  for arg in "$@"; do
    printf ' %q' "$arg"
  done
  printf ' > %q 2>&1\n' "$LOG"
  printf 'echo $? > %q\n' "$DONE"
} > "$DERIVED/run.sh"
chmod +x "$DERIVED/run.sh"

: "${PASEO_WS:?set PASEO_WS to the macOS GUI Paseo workspace id}"
TID=$("$PASEO" terminal create --workspace "$PASEO_WS" --name "$TERM_NAME" --json \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
trap '"$PASEO" terminal kill "$TID" >/dev/null 2>&1 || true' EXIT
"$PASEO" terminal send-keys "$TID" "zsh \"$DERIVED/run.sh\"" Enter
while [ ! -f "$DONE" ]; do sleep 2; done
RC=$(cat "$DONE")
if [ "$RC" != 0 ]; then
  grep -E "error:|duplicate symbol|BUILD FAILED|Undefined" "$LOG" | sort | uniq -c | sort -rn | head -30
  echo "RESULT: build failed rc=$RC log=$LOG" >&2
  exit 1
fi
