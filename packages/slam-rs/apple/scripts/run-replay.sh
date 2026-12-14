#!/bin/zsh
# Replay a pushed clip on the device and copy its run (console log, result.json, poses.csv) back.
# Usage: scripts/run-replay.sh <device udid> <clip name> <out dir> [app args...]   e.g. -backend gpu -threads 1
set -eu
UDID=${1:?udid}; CLIP=${2:?clip}; OUT=${3:?out dir}; shift 3
mkdir -p "$OUT"
LOG="$OUT/console.log"
timeout 900 xcrun devicectl device process launch --console --terminate-existing --device "$UDID" com.emve.SlamNative \
  -- -clip "$CLIP" -autoquit 1 "$@" > "$LOG" 2>&1 || true
grep SLAMIOS "$LOG" | grep -v '^SLAMIOS log' || true
RUN=$(tr -d '\r' < "$LOG" | sed -n 's/.*run_dir=\([^ ]*\).*/\1/p' | tail -1)
[ -n "$RUN" ] || { echo "RESULT: no run_dir in $LOG"; exit 1; }
# The device console ends lines with CR (stripped above); devicectl copies into a path without spaces, then mv.
TMP=$(mktemp -d /tmp/slamnative-run.XXXXXX)
xcrun devicectl device copy from --device "$UDID" --domain-type appDataContainer --domain-identifier com.emve.SlamNative \
  --source "Documents/runs/$RUN" --destination "$TMP/run" > /dev/null 2>&1
rm -rf "$OUT/run"; mv "$TMP/run" "$OUT/run"; rmdir "$TMP"
ls "$OUT/run"
