#!/usr/bin/env bash
# Build libslam_rs_ios.a, sign SlamNative, and install it on one paired device (or simulator with `sim <udid>`).
# Usage: scripts/build-install.sh <device udid> [rust features]
#        scripts/build-install.sh sim <sim udid> [rust features]
set -euo pipefail
if [[ "${1:-}" == sim ]]; then
  SIM=1
  UDID=${2:?simulator udid}
  FEAT=${3:-gpu-wgpu,backend,catalog}
  TARGET=aarch64-apple-ios-sim
  DEST="generic/platform=iOS Simulator"
  PRODUCTS=Release-iphonesimulator
else
  SIM=0
  UDID=${1:?device udid}
  FEAT=${2:-gpu-wgpu,backend,catalog}
  TARGET=aarch64-apple-ios
  DEST="generic/platform=iOS"
  PRODUCTS=Release-iphoneos
fi
APPLE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$APPLE/../../.." && pwd)"
# shellcheck source=../../../../scripts/ios/signing.sh
source "$ROOT/scripts/ios/signing.sh"

"$APPLE/scripts/build-rust.sh" "$FEAT" "$TARGET"
mkdir -p "$APPLE/Resources"
cp "$APPLE/../configs/mono_phone_config.json" "$APPLE/Resources/"
[[ -f "$APPLE/../configs/euroc_config.json" ]] && cp "$APPLE/../configs/euroc_config.json" "$APPLE/Resources/"
[[ $SIM -eq 0 ]] && ios_ensure_signing "$APPLE"

(cd "$APPLE" && xcodegen generate -q)
DERIVED="$APPLE/build/dd-$TARGET"
LIB_DIR="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/release"

if [[ $SIM -eq 1 ]]; then
  xcodebuild -project "$APPLE/SlamNative.xcodeproj" -scheme SlamNative -configuration Release \
    -destination "$DEST" -derivedDataPath "$DERIVED" \
    CODE_SIGNING_ALLOWED=NO ARCHS=arm64 ONLY_ACTIVE_ARCH=NO \
    SLAM_LIB_DIR="$LIB_DIR" build
  APP="$DERIVED/Build/Products/$PRODUCTS/SlamNative.app"
  [[ "${NO_INSTALL:-0}" == 1 ]] || xcrun simctl install "$UDID" "$APP"
  exit 0
fi

ios_xcodebuild_signed "$ROOT" "$APPLE" "$DERIVED" slam-native-build com.emve.SlamNative \
  -project "$APPLE/SlamNative.xcodeproj" -scheme SlamNative -configuration Release \
  -destination "$DEST" -derivedDataPath "$DERIVED" \
  SLAM_LIB_DIR="$LIB_DIR"

APP="$DERIVED/Build/Products/$PRODUCTS/SlamNative.app"
[[ "${NO_INSTALL:-0}" == 1 ]] && { echo "RESULT: built (not installed): $APP"; exit 0; }
xcrun devicectl device install app --device "$UDID" "$APP"
echo "RESULT: installed $APP"
