#!/bin/zsh
# Build libslam_rs_ios.a, sign SlamNative, and install it on one paired device (or simulator with `sim <udid>`).
# Usage: scripts/build-install.sh <device udid> [rust features]
#        scripts/build-install.sh sim <sim udid> [rust features]
set -eu
if [ "${1:-}" = sim ]; then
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
"$APPLE/scripts/build-rust.sh" "$FEAT" "$TARGET"
mkdir -p "$APPLE/Resources"
cp "$APPLE/../configs/mono_phone_config.json" "$APPLE/Resources/"
[ -f "$APPLE/../configs/euroc_config.json" ] && cp "$APPLE/../configs/euroc_config.json" "$APPLE/Resources/"
if [ ! -f "$APPLE/Signing.local.xcconfig" ] && [ -f /Volumes/cvbuild/robocap-ipad/ios/Signing.local.xcconfig ]; then
  cp /Volumes/cvbuild/robocap-ipad/ios/Signing.local.xcconfig "$APPLE/Signing.local.xcconfig"
fi
if [ $SIM = 0 ] && [ ! -f "$APPLE/Signing.local.xcconfig" ]; then
  echo "error: create $APPLE/Signing.local.xcconfig with DEVELOPMENT_TEAM = <team id>" >&2
  exit 1
fi
(cd "$APPLE" && /opt/homebrew/bin/xcodegen generate -q)
DERIVED="$APPLE/build/dd-$TARGET"
LIB_DIR="${CARGO_TARGET_DIR:-$ROOT/target}/$TARGET/release"

if [ $SIM = 1 ]; then
  xcodebuild -project "$APPLE/SlamNative.xcodeproj" -scheme SlamNative -configuration Release \
    -destination "$DEST" -derivedDataPath "$DERIVED" \
    CODE_SIGNING_ALLOWED=NO ARCHS=arm64 ONLY_ACTIVE_ARCH=NO \
    SLAM_LIB_DIR="$LIB_DIR" build
  APP="$DERIVED/Build/Products/$PRODUCTS/SlamNative.app"
  [ "${NO_INSTALL:-0}" = 1 ] || xcrun simctl install "$UDID" "$APP"
  exit 0
fi

TEAM=$(sed -n 's/^[[:space:]]*DEVELOPMENT_TEAM[[:space:]]*=[[:space:]]*\([^[:space:]]*\).*/\1/p' "$APPLE/Signing.local.xcconfig" | tail -n 1)
KC="${SLAM_SIGNING_KEYCHAIN:-$HOME/Library/Keychains/slam-signing.keychain-db}"
SECRETS="${SLAM_SECRETS_ENV:-$HOME/.secrets.env}"
PASEO="${PASEO_BIN:-$HOME/.pixi/bin/paseo}"

if [ -f "$KC" ]; then
  if [ -z "${SLAM_SIGNING_KEYCHAIN_PASS:-}" ] && [ -f "$SECRETS" ]; then
    set -a; source "$SECRETS"; set +a
  fi
  if [ -n "${SLAM_SIGNING_KEYCHAIN_PASS:-}" ]; then
    cleanup_kc() { security lock-keychain "$KC" >/dev/null 2>&1 || true; }
    trap cleanup_kc EXIT
    security list-keychains -d user -s "$KC" "$HOME/Library/Keychains/login.keychain-db" >/dev/null
    security unlock-keychain -p "$SLAM_SIGNING_KEYCHAIN_PASS" "$KC" >/dev/null
    PROFILE_UUID="${SLAM_PROVISIONING_PROFILE:-}"
    if [ -z "$PROFILE_UUID" ]; then
      PROFILE_UUID=$(python3 - "$TEAM" << 'PY'
import glob, os, plistlib, re, sys
team = sys.argv[1]
dirs = [
    os.path.expanduser("~/Library/Developer/Xcode/UserData/Provisioning Profiles"),
    os.path.expanduser("~/Library/MobileDevice/Provisioning Profiles"),
]
best = None
for d in dirs:
    for p in sorted(glob.glob(os.path.join(d, "*.mobileprovision"))):
        with open(p, "rb") as f:
            m = re.search(rb"<\?xml.*?</plist>", f.read(), re.S)
        if not m:
            continue
        pl = plistlib.loads(m.group(0))
        if team not in pl.get("TeamIdentifier", []):
            continue
        app_id = pl.get("Entitlements", {}).get("application-identifier", "")
        if app_id == f"{team}.com.emve.SlamNative":
            print(pl["UUID"])
            sys.exit(0)
        if app_id == f"{team}.*":
            best = pl["UUID"]
if best:
    print(best)
PY
)
    fi
    if [ -z "$PROFILE_UUID" ]; then
      echo "error: no installed .mobileprovision for team $TEAM (set SLAM_PROVISIONING_PROFILE)" >&2
      exit 1
    fi
    xcodebuild -project "$APPLE/SlamNative.xcodeproj" -scheme SlamNative -configuration Release \
      -destination "$DEST" -derivedDataPath "$DERIVED" \
      CODE_SIGN_STYLE=Manual DEVELOPMENT_TEAM="$TEAM" CODE_SIGN_IDENTITY="Apple Development" \
      PROVISIONING_PROFILE_SPECIFIER="$PROFILE_UUID" \
      SLAM_LIB_DIR="$LIB_DIR" build
  fi
elif [ -n "${SSH_CONNECTION:-}" ] && [ -x "$PASEO" ]; then
  # SSH cannot unlock the data-protection keychain; dispatch xcodebuild inside the GUI Paseo daemon session.
  LOG="$DERIVED/xcodebuild.log"; DONE="$DERIVED/xcodebuild.rc"
  mkdir -p "$DERIVED"; rm -f "$LOG" "$DONE"
  cat > "$DERIVED/run.sh" <<EOS
#!/bin/zsh
cd "$APPLE"
xcodebuild -project SlamNative.xcodeproj -scheme SlamNative -configuration Release \
  -destination "$DEST" -derivedDataPath "$DERIVED" -allowProvisioningUpdates \
  SLAM_LIB_DIR="$LIB_DIR" build > "$LOG" 2>&1
echo \$? > "$DONE"
EOS
  chmod +x "$DERIVED/run.sh"
  TID=$("$PASEO" terminal create --workspace "${PASEO_WS:-wks_c1fef150a386a9c4}" --name slam-native-build --json | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
  trap '"$PASEO" terminal kill "$TID" >/dev/null 2>&1 || true' EXIT
  "$PASEO" terminal send-keys "$TID" "zsh \"$DERIVED/run.sh\"" Enter
  while [ ! -f "$DONE" ]; do sleep 2; done
  RC=$(cat "$DONE")
  if [ "$RC" != 0 ]; then
    grep -E "error:|BUILD FAILED|Undefined" "$LOG" | tail -30
    echo "RESULT: build failed rc=$RC log=$LOG" >&2
    exit 1
  fi
else
  xcodebuild -project "$APPLE/SlamNative.xcodeproj" -scheme SlamNative -configuration Release \
    -destination "$DEST" -derivedDataPath "$DERIVED" -allowProvisioningUpdates \
    SLAM_LIB_DIR="$LIB_DIR" build
fi

APP="$DERIVED/Build/Products/$PRODUCTS/SlamNative.app"
[ "${NO_INSTALL:-0}" = 1 ] && { echo "RESULT: built (not installed): $APP"; exit 0; }
xcrun devicectl device install app --device "$UDID" "$APP"
echo "RESULT: installed $APP"
