#!/bin/zsh
# Build libslam_rs_ios.a, sign SlamNative, and install it on one paired device.
# Usage: scripts/build-install.sh <device udid> [rust features]
#
# For unattended signing over SSH (where login.keychain-db is locked), place
# the team's Apple Development identity in ~/Library/Keychains/slam-signing.keychain-db
# and set SLAM_SIGNING_KEYCHAIN_PASS in ~/.secrets.env (chmod 600). When present,
# this script unlocks that keychain for the build, signs manually against the
# installed .mobileprovision (avoiding -allowProvisioningUpdates / login keychain),
# and re-locks it on exit.
set -eu
UDID=${1:?device udid}
FEAT=${2:-}
APPLE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$APPLE/../../.." && pwd)"
"$APPLE/scripts/build-rust.sh" "$FEAT"
mkdir -p "$APPLE/Resources"
cp "$APPLE/../configs/mono_phone_config.json" "$APPLE/Resources/"
[ -f "$APPLE/../configs/euroc_config.json" ] && cp "$APPLE/../configs/euroc_config.json" "$APPLE/Resources/"
if [ ! -f "$APPLE/Signing.local.xcconfig" ]; then
  echo "error: create $APPLE/Signing.local.xcconfig with DEVELOPMENT_TEAM = <team id>" >&2
  exit 1
fi
TEAM=$(sed -n 's/^[[:space:]]*DEVELOPMENT_TEAM[[:space:]]*=[[:space:]]*\([^[:space:]]*\).*/\1/p' "$APPLE/Signing.local.xcconfig" | tail -n 1)
(cd "$APPLE" && xcodegen generate -q)
DERIVED="$APPLE/build/dd"

KC="${SLAM_SIGNING_KEYCHAIN:-$HOME/Library/Keychains/slam-signing.keychain-db}"
SECRETS="${SLAM_SECRETS_ENV:-$HOME/.secrets.env}"
SIGN_ARGS=(-allowProvisioningUpdates)
if [ -f "$KC" ]; then
  if [ -z "${SLAM_SIGNING_KEYCHAIN_PASS:-}" ] && [ -f "$SECRETS" ]; then
    set -a
    # shellcheck disable=SC1090
    source "$SECRETS"
    set +a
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
    SIGN_ARGS=(
      CODE_SIGN_STYLE=Manual
      DEVELOPMENT_TEAM="$TEAM"
      CODE_SIGN_IDENTITY="Apple Development"
      PROVISIONING_PROFILE_SPECIFIER="$PROFILE_UUID"
    )
  fi
fi

xcodebuild -project "$APPLE/SlamNative.xcodeproj" -scheme SlamNative -configuration Release \
  -destination generic/platform=iOS -derivedDataPath "$DERIVED" \
  "${SIGN_ARGS[@]}" \
  SLAM_LIB_DIR="${CARGO_TARGET_DIR:-$ROOT/target}/aarch64-apple-ios/release" build
APP="$DERIVED/Build/Products/Release-iphoneos/SlamNative.app"
xcrun devicectl device install app --device "$UDID" "$APP"
