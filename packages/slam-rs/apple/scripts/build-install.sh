#!/bin/zsh
# Build libslam_rs_ios.a, sign SlamNative and install it on one paired device. Runs over ssh on the Mac mini:
# xcodebuild runs in a paseo terminal (the Aqua session, where the login keychain can sign).
# Usage: scripts/build-install.sh <device udid> [rust features]
set -eu
UDID=${1:?device udid}
FEAT=${2:-}
APPLE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$APPLE/../../.." && pwd)"
"$APPLE/scripts/build-rust.sh" "$FEAT"
mkdir -p "$APPLE/Resources"
cp "$APPLE/../configs/mono_phone_config.json" "$APPLE/Resources/"
[ -f "$APPLE/Signing.local.xcconfig" ] || cp /Volumes/cvbuild/robocap-ipad/ios/Signing.local.xcconfig "$APPLE/Signing.local.xcconfig"
(cd "$APPLE" && /opt/homebrew/bin/xcodegen generate -q)
DERIVED="$APPLE/build/dd"
LOG="$DERIVED/xcodebuild.log"; DONE="$DERIVED/xcodebuild.rc"
mkdir -p "$DERIVED"; rm -f "$LOG" "$DONE"
cat > "$DERIVED/run.sh" <<EOS
#!/bin/zsh
cd "$APPLE"
xcodebuild -project SlamNative.xcodeproj -scheme SlamNative -configuration Release -destination generic/platform=iOS \
  -derivedDataPath "$DERIVED" -allowProvisioningUpdates SLAM_LIB_DIR="$ROOT/target/aarch64-apple-ios/release" build > "$LOG" 2>&1
echo \$? > "$DONE"
EOS
chmod +x "$DERIVED/run.sh"
PASEO=$HOME/.pixi/bin/paseo
TID=$($PASEO terminal create --workspace "${PASEO_WS:-wks_c1fef150a386a9c4}" --name slam-native-build --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
trap '$PASEO terminal kill "$TID" >/dev/null 2>&1 || true' EXIT
$PASEO terminal send-keys "$TID" "zsh $DERIVED/run.sh" Enter
while [ ! -f "$DONE" ]; do sleep 2; done
RC=$(cat "$DONE")
if [ "$RC" != 0 ]; then grep -E "error:|BUILD FAILED" "$LOG" | tail -30; echo "RESULT: build failed rc=$RC log=$LOG"; exit 1; fi
APP="$DERIVED/Build/Products/Release-iphoneos/SlamNative.app"
ls -l "$APP/SlamNative" | awk '{print "binary bytes", $5}'
xcrun devicectl device install app --device "$UDID" "$APP" 2>&1 | tail -3
echo "RESULT: installed"
