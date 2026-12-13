#!/bin/zsh
# Build SlamViewer (slam-rs + the native Rerun viewer in one app), sign it and install it on one device.
# Two Rust static libraries each carry a copy of std, so slam-rs is first pre-linked (ld -r) into one object whose only
# global symbols are its C ABI (slam_ios_*); the canonical viewer's librerun_ios.a (packages/canonical-viewer,
# tools/build_ios.sh) then links beside it. RERUN_IOS_LIB=<path> links a prebuilt library instead.
# Usage: scripts/build-viewer.sh <device udid>     (signed, installed on the device)
#        scripts/build-viewer.sh sim <sim udid>    (simulator build, installed in that booted simulator)
set -eu
APPLE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$APPLE/../../.." && pwd)"
if [ "$1" = sim ]; then
  SIM=1; UDID=${2:?simulator udid}; TARGET=aarch64-apple-ios-sim; SDK=iphonesimulator; PLATFORM=ios-simulator
  DEST="generic/platform=iOS Simulator"; PRODUCTS=Release-iphonesimulator
else
  SIM=0; UDID=$1; TARGET=aarch64-apple-ios; SDK=iphoneos; PLATFORM=ios; DEST="generic/platform=iOS"; PRODUCTS=Release-iphoneos
fi
TARGET=$TARGET "$APPLE/scripts/build-rust.sh" gpu-wgpu,viewer
OUTDIR="$APPLE/build/viewer-$TARGET"; mkdir -p "$OUTDIR"
LIB="$ROOT/target/$TARGET/release/libslam_rs_ios.a"
# The Mac mini's rustup toolchain (as build-rust.sh) until the pixi lane canonical-viewer-ios-build is locked.
export RUSTUP_HOME=${RUSTUP_HOME:-/Volumes/cvbuild/rustup} CARGO_HOME=${CARGO_HOME:-/Volumes/cvbuild/cargo}
export PATH=$CARGO_HOME/bin:$PATH CARGO_TOOLCHAIN=${CARGO_TOOLCHAIN:-1.98.1}
if [ -n "${RERUN_IOS_LIB:-}" ]; then RERUN_LIB=$RERUN_IOS_LIB
else RERUN_LIB=$("$ROOT/packages/canonical-viewer/tools/build_ios.sh" $([ $SIM = 1 ] && echo sim || echo device) | tail -1); fi
ls -l "$RERUN_LIB" | awk '{print "viewer library bytes", $5}'
# The C ABI of crates/slam-rs-ios (lib.rs, viewer.rs).
printf '%s\n' _slam_ios_replay _slam_ios_free _slam_ios_progress _slam_ios_stop _slam_ios_start_viewer \
  _slam_ios_viewer_replay _slam_live_start _slam_live_push_gyro _slam_live_push_accel _slam_live_push_frame \
  _slam_live_status _slam_live_stop _slam_live_push_video _slam_ios_log_start _slam_ios_quarter_turns _slam_ios_viewer_port > "$OUTDIR/exported.txt"
xcrun -sdk $SDK ld -r -arch arm64 -platform_version $PLATFORM 17.0 27.2 -all_load \
  -exported_symbols_list "$OUTDIR/exported.txt" "$LIB" -o "$OUTDIR/slam_rs_ios_viewer.o"
ls -l "$OUTDIR/slam_rs_ios_viewer.o" | awk '{print "slam object bytes", $5}'
mkdir -p "$APPLE/Resources"
cp "$APPLE/../configs/mono_phone_config.json" "$APPLE/Resources/"
cp "$APPLE/blueprints/"*.rbl "$APPLE/Resources/"
[ -f "$APPLE/Signing.local.xcconfig" ] || cp /Volumes/cvbuild/robocap-ipad/ios/Signing.local.xcconfig "$APPLE/Signing.local.xcconfig"
(cd "$APPLE" && /opt/homebrew/bin/xcodegen generate -q)
DERIVED="$APPLE/build/dd-viewer-$TARGET"
LOG="$DERIVED/xcodebuild.log"; DONE="$DERIVED/xcodebuild.rc"
mkdir -p "$DERIVED"; rm -f "$LOG" "$DONE"
cat > "$DERIVED/run.sh" <<EOS
#!/bin/zsh
cd "$APPLE"
xcodebuild -project SlamNative.xcodeproj -scheme SlamViewer -configuration Release -destination "$DEST" \
  -derivedDataPath "$DERIVED" -allowProvisioningUpdates SLAM_VIEWER_OBJ="$OUTDIR/slam_rs_ios_viewer.o" RERUN_IOS_LIB="$RERUN_LIB" \
  \$( [ $SIM = 1 ] && echo CODE_SIGNING_ALLOWED=NO ARCHS=arm64 ONLY_ACTIVE_ARCH=NO ) build > "$LOG" 2>&1
echo \$? > "$DONE"
EOS
chmod +x "$DERIVED/run.sh"
PASEO=$HOME/.pixi/bin/paseo
TID=$($PASEO terminal create --workspace "${PASEO_WS:-wks_c1fef150a386a9c4}" --name slam-viewer-build --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
trap '$PASEO terminal kill "$TID" >/dev/null 2>&1 || true' EXIT
$PASEO terminal send-keys "$TID" "zsh $DERIVED/run.sh" Enter
while [ ! -f "$DONE" ]; do sleep 2; done
RC=$(cat "$DONE")
if [ "$RC" != 0 ]; then grep -E "error:|duplicate symbol|BUILD FAILED|Undefined" "$LOG" | sort | uniq -c | sort -rn | head -30; echo "RESULT: build failed rc=$RC log=$LOG"; exit 1; fi
APP="$DERIVED/Build/Products/$PRODUCTS/SlamViewer.app"
ls -l "$APP/SlamViewer" | awk '{print "binary bytes", $5}'
# NO_INSTALL=1: build only, for a device that is in use.
if [ "${NO_INSTALL:-0}" = 1 ]; then echo "RESULT: built (not installed): $APP"; exit 0; fi
if [ $SIM = 1 ]; then xcrun simctl install "$UDID" "$APP"; else xcrun devicectl device install app --device "$UDID" "$APP" > "$DERIVED/install.log" 2>&1 || { tail -3 "$DERIVED/install.log"; echo "RESULT: built, install failed (app: $APP)"; exit 1; }; fi
echo "RESULT: installed"
