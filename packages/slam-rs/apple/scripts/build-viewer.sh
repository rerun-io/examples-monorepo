#!/bin/zsh
# Build SlamViewer (slam-rs + the native Rerun viewer in one app), sign it and install it on one device.
# Two Rust static libraries each carry a copy of std, so slam-rs is first pre-linked (ld -r) into one object whose only
# global symbols are its C ABI (slam_ios_*); the viewer's librerun_ios.a (rerun-ios-native fork, prebuilt on the Mac
# mini) then links beside it.  Usage: scripts/build-viewer.sh <device udid>
set -eu
UDID=${1:?device udid}
APPLE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$APPLE/../../.." && pwd)"
"$APPLE/scripts/build-rust.sh" gpu-wgpu,viewer
OUTDIR="$APPLE/build/viewer"; mkdir -p "$OUTDIR"
LIB="$ROOT/target/aarch64-apple-ios/release/libslam_rs_ios.a"
# The C ABI of crates/slam-rs-ios (lib.rs, viewer.rs).
printf '%s\n' _slam_ios_replay _slam_ios_free _slam_ios_progress _slam_ios_stop _slam_ios_start_viewer > "$OUTDIR/exported.txt"
xcrun -sdk iphoneos ld -r -arch arm64 -platform_version ios 17.0 27.2 -all_load \
  -exported_symbols_list "$OUTDIR/exported.txt" "$LIB" -o "$OUTDIR/slam_rs_ios_viewer.o"
ls -l "$OUTDIR/slam_rs_ios_viewer.o" | awk '{print "slam object bytes", $5}'
mkdir -p "$APPLE/Resources"
cp "$APPLE/../configs/mono_phone_config.json" "$APPLE/Resources/"
[ -f "$APPLE/Signing.local.xcconfig" ] || cp /Volumes/cvbuild/robocap-ipad/ios/Signing.local.xcconfig "$APPLE/Signing.local.xcconfig"
(cd "$APPLE" && /opt/homebrew/bin/xcodegen generate -q)
DERIVED="$APPLE/build/dd-viewer"
LOG="$DERIVED/xcodebuild.log"; DONE="$DERIVED/xcodebuild.rc"
mkdir -p "$DERIVED"; rm -f "$LOG" "$DONE"
cat > "$DERIVED/run.sh" <<EOS
#!/bin/zsh
cd "$APPLE"
xcodebuild -project SlamNative.xcodeproj -scheme SlamViewer -configuration Release -destination generic/platform=iOS \
  -derivedDataPath "$DERIVED" -allowProvisioningUpdates build > "$LOG" 2>&1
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
APP="$DERIVED/Build/Products/Release-iphoneos/SlamViewer.app"
ls -l "$APP/SlamViewer" | awk '{print "binary bytes", $5}'
xcrun devicectl device install app --device "$UDID" "$APP" 2>&1 | tail -1
echo "RESULT: installed"
