#!/bin/zsh
# Build SlamViewer (slam-rs + canonical Rerun native viewer in one iPad app), sign, and install.
# Usage: scripts/build-viewer.sh <device udid>
#        scripts/build-viewer.sh sim <sim udid>
set -eu
APPLE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$APPLE/../../.." && pwd)"
if [ "${1:-}" = sim ]; then
  SIM=1; UDID=${2:?simulator udid}; TARGET=aarch64-apple-ios-sim; SDK=iphonesimulator; PLATFORM=ios-simulator
  DEST="generic/platform=iOS Simulator"; PRODUCTS=Release-iphonesimulator
else
  SIM=0; UDID=${1:?device udid}; TARGET=aarch64-apple-ios; SDK=iphoneos; PLATFORM=ios
  DEST="generic/platform=iOS"; PRODUCTS=Release-iphoneos
fi
FEAT=${FEAT:-gpu-wgpu,backend,catalog,viewer}
"$APPLE/scripts/build-rust.sh" "$FEAT" "$TARGET"
OUTDIR="$APPLE/build/viewer-$TARGET"; mkdir -p "$OUTDIR"
LIB="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/release/libslam_rs_ios.a"

if [ -n "${RERUN_IOS_LIB:-}" ]; then
  RERUN_LIB="$RERUN_IOS_LIB"
elif [ -f "/Volumes/External macOS/ipad-live-build/canonical-target/$TARGET/release/librerun_ios.a" ]; then
  RERUN_LIB="/Volumes/External macOS/ipad-live-build/canonical-target/$TARGET/release/librerun_ios.a"
else
  echo "error: set RERUN_IOS_LIB to canonical librerun_ios.a for $TARGET" >&2
  exit 1
fi
ls -lh "$RERUN_LIB"

# Pre-link libslam_rs_ios.a exposing only its C ABI so its Rust std does not collide with librerun_ios.a.
printf '%s\n' \
  _slam_ios_replay _slam_ios_free _slam_ios_progress _slam_ios_stop \
  _slam_ios_start_viewer _slam_ios_viewer_catalog _slam_ios_catalog_status \
  _slam_live_start _slam_live_push_gyro _slam_live_push_accel _slam_live_push_frame \
  _slam_live_status _slam_live_stop _slam_live_push_video \
  _slam_ios_log_start _slam_ios_quarter_turns _slam_ios_viewer_port > "$OUTDIR/exported.txt"
xcrun -sdk "$SDK" ld -r -arch arm64 -platform_version "$PLATFORM" 17.0 27.2 -all_load \
  -exported_symbols_list "$OUTDIR/exported.txt" "$LIB" -o "$OUTDIR/slam_rs_ios_viewer.o"
ls -lh "$OUTDIR/slam_rs_ios_viewer.o"

mkdir -p "$APPLE/Resources"
find "$APPLE/Resources" -maxdepth 1 -name '*.rbl' -delete
cp "$APPLE/../configs/mono_phone_config.json" "$APPLE/Resources/"
[ -f "$APPLE/../configs/euroc_config.json" ] && cp "$APPLE/../configs/euroc_config.json" "$APPLE/Resources/"
cp "$APPLE/blueprints/"*.rbl "$APPLE/Resources/"
if [ ! -f "$APPLE/Signing.local.xcconfig" ] && [ -f /Volumes/cvbuild/robocap-ipad/ios/Signing.local.xcconfig ]; then
  cp /Volumes/cvbuild/robocap-ipad/ios/Signing.local.xcconfig "$APPLE/Signing.local.xcconfig"
fi
(cd "$APPLE" && /opt/homebrew/bin/xcodegen generate -q)
DERIVED="$APPLE/build/dd-viewer-$TARGET"
LOG="$DERIVED/xcodebuild.log"; DONE="$DERIVED/xcodebuild.rc"
mkdir -p "$DERIVED"; rm -f "$LOG" "$DONE"

if [ $SIM = 1 ]; then
  xcodebuild -project "$APPLE/SlamNative.xcodeproj" -scheme SlamViewer -configuration Release \
    -destination "$DEST" -derivedDataPath "$DERIVED" \
    CODE_SIGNING_ALLOWED=NO ARCHS=arm64 ONLY_ACTIVE_ARCH=NO \
    SLAM_VIEWER_OBJ="$OUTDIR/slam_rs_ios_viewer.o" RERUN_IOS_LIB="$RERUN_LIB" build > "$LOG" 2>&1 || {
      grep -E "error:|duplicate symbol|BUILD FAILED|Undefined" "$LOG" | tail -30
      echo "RESULT: sim build failed log=$LOG" >&2
      exit 1
    }
else
  PASEO="${PASEO_BIN:-$HOME/.pixi/bin/paseo}"
  cat > "$DERIVED/run.sh" <<EOS
#!/bin/zsh
cd "$APPLE"
xcodebuild -project SlamNative.xcodeproj -scheme SlamViewer -configuration Release \
  -destination "$DEST" -derivedDataPath "$DERIVED" -allowProvisioningUpdates \
  SLAM_VIEWER_OBJ="$OUTDIR/slam_rs_ios_viewer.o" RERUN_IOS_LIB="$RERUN_LIB" build > "$LOG" 2>&1
echo \$? > "$DONE"
EOS
  chmod +x "$DERIVED/run.sh"
  TID=$("$PASEO" terminal create --workspace "${PASEO_WS:-wks_c1fef150a386a9c4}" --name slam-viewer-build --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
  trap '"$PASEO" terminal kill "$TID" >/dev/null 2>&1 || true' EXIT
  "$PASEO" terminal send-keys "$TID" "zsh \"$DERIVED/run.sh\"" Enter
  while [ ! -f "$DONE" ]; do sleep 2; done
  RC=$(cat "$DONE")
  if [ "$RC" != 0 ]; then
    grep -E "error:|duplicate symbol|BUILD FAILED|Undefined" "$LOG" | sort | uniq -c | sort -rn | head -30
    echo "RESULT: build failed rc=$RC log=$LOG" >&2
    exit 1
  fi
fi

APP="$DERIVED/Build/Products/$PRODUCTS/SlamViewer.app"
ls -lh "$APP/SlamViewer"
[ "${NO_INSTALL:-0}" = 1 ] && { echo "RESULT: built (not installed): $APP"; exit 0; }
if [ $SIM = 1 ]; then
  xcrun simctl install "$UDID" "$APP"
else
  xcrun devicectl device install app --device "$UDID" "$APP"
fi
echo "RESULT: installed $APP"
