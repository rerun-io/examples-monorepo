#!/bin/zsh
# Build libslam_rs_ios.a, sign SlamNative, and install it on one paired device.
# Usage: scripts/build-install.sh <device udid> [rust features]
set -eu
UDID=${1:?device udid}
FEAT=${2:-}
APPLE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$APPLE/../../.." && pwd)"
"$APPLE/scripts/build-rust.sh" "$FEAT"
mkdir -p "$APPLE/Resources"
cp "$APPLE/../configs/mono_phone_config.json" "$APPLE/Resources/"
if [ ! -f "$APPLE/Signing.local.xcconfig" ]; then
  echo "error: create $APPLE/Signing.local.xcconfig with DEVELOPMENT_TEAM = <team id>" >&2
  exit 1
fi
(cd "$APPLE" && xcodegen generate -q)
DERIVED="$APPLE/build/dd"
xcodebuild -project "$APPLE/SlamNative.xcodeproj" -scheme SlamNative -configuration Release \
  -destination generic/platform=iOS -derivedDataPath "$DERIVED" -allowProvisioningUpdates \
  SLAM_LIB_DIR="${CARGO_TARGET_DIR:-$ROOT/target}/aarch64-apple-ios/release" build
APP="$DERIVED/Build/Products/Release-iphoneos/SlamNative.app"
xcrun devicectl device install app --device "$UDID" "$APP"
