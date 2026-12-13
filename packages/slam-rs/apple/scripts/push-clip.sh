#!/bin/zsh
# Copy a clip directory (clip.json, calib.json, imu.csv, frames.u8) into SlamNative's Documents/clips/<name>.
# Usage: scripts/push-clip.sh <device udid> <clip dir> <name>
set -eu
UDID=${1:?udid}; SRC=${2:?clip dir}; NAME=${3:?name}
xcrun devicectl device copy to --device "$UDID" --domain-type appDataContainer --domain-identifier com.emve.SlamNative \
  --source "$SRC" --destination "Documents/clips/$NAME" 2>&1 | tail -2
