#!/usr/bin/env bash
# Shared iOS signing setup and signed/unsigned xcodebuild dispatch.
# Source this file from app build scripts, then call:
#   ios_ensure_signing <apple_dir>
#   ios_xcodebuild_unsigned <derived_dir> <xcodebuild args...>
#   ios_xcodebuild_signed <repo_root> <apple_dir> <derived_dir> <term_name> <bundle_id> <xcodebuild args...>

ios_ensure_signing() {
  local apple_dir=${1:?apple dir}
  local target="$apple_dir/Signing.local.xcconfig"
  if [[ -f "$target" ]]; then
    return 0
  fi
  local candidate
  for candidate in \
    "${IOS_SIGNING_XCCONFIG:-}" \
    "${SLAM_SIGNING_XCCONFIG:-}" \
    "$HOME/.config/emve/Signing.local.xcconfig"; do
    if [[ -n "$candidate" && -f "$candidate" ]]; then
      cp "$candidate" "$target"
      return 0
    fi
  done
  echo "error: create $target with DEVELOPMENT_TEAM = <team id> (or set IOS_SIGNING_XCCONFIG)" >&2
  return 1
}

ios_xcodebuild_unsigned() {
  local derived=${1:?derived dir}
  shift 1
  local log="$derived/xcodebuild.log"
  mkdir -p "$derived"
  rm -f "$log" "$derived/xcodebuild.rc"
  xcodebuild "$@" -derivedDataPath "$derived" \
    CODE_SIGNING_ALLOWED=NO ARCHS=arm64 ONLY_ACTIVE_ARCH=NO build > "$log" 2>&1 || {
    grep -E "error:|duplicate symbol|BUILD FAILED|Undefined" "$log" | tail -30 || true
    echo "RESULT: unsigned build failed log=$log" >&2
    return 1
  }
}

ios_find_profile_uuid() {
  local team=${1:?team id}
  local bundle_id=${2:?bundle id}
  python3 - "$team" "$bundle_id" << 'PY'
import glob, os, plistlib, re, sys
team, bundle_id = sys.argv[1], sys.argv[2]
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
        if app_id == f"{team}.{bundle_id}":
            print(pl["UUID"])
            sys.exit(0)
        if app_id == f"{team}.*":
            best = pl["UUID"]
if best:
    print(best)
PY
}

ios_xcodebuild_signed() {
  local repo_root=${1:?repo root}
  local apple_dir=${2:?apple dir}
  local derived=${3:?derived dir}
  local term_name=${4:?term name}
  local bundle_id=${5:?bundle id}
  shift 5

  local team kc secrets paseo_bin kc_pass profile_uuid
  team=$(sed -n 's/^[[:space:]]*DEVELOPMENT_TEAM[[:space:]]*=[[:space:]]*\([^[:space:]]*\).*/\1/p' "$apple_dir/Signing.local.xcconfig" | tail -n 1)
  kc="${IOS_SIGNING_KEYCHAIN:-${SLAM_SIGNING_KEYCHAIN:-$HOME/Library/Keychains/slam-signing.keychain-db}}"
  secrets="${IOS_SECRETS_ENV:-${SLAM_SECRETS_ENV:-$HOME/.secrets.env}}"
  paseo_bin="${PASEO_BIN:-$(command -v paseo 2>/dev/null || echo "$HOME/.pixi/bin/paseo")}"

  if [[ -f "$kc" ]]; then
    if [[ -z "${IOS_SIGNING_KEYCHAIN_PASS:-${SLAM_SIGNING_KEYCHAIN_PASS:-}}" && -f "$secrets" ]]; then
      set -a; source "$secrets"; set +a
    fi
    kc_pass="${IOS_SIGNING_KEYCHAIN_PASS:-${SLAM_SIGNING_KEYCHAIN_PASS:-}}"
    if [[ -n "$kc_pass" ]]; then
      profile_uuid="${IOS_PROVISIONING_PROFILE:-${SLAM_PROVISIONING_PROFILE:-}}"
      [[ -n "$profile_uuid" ]] || profile_uuid=$(ios_find_profile_uuid "$team" "$bundle_id")
      if [[ -z "$profile_uuid" ]]; then
        echo "error: no installed .mobileprovision for team $team ($bundle_id); set IOS_PROVISIONING_PROFILE" >&2
        return 1
      fi
      security list-keychains -d user -s "$kc" "$HOME/Library/Keychains/login.keychain-db" >/dev/null
      security unlock-keychain -p "$kc_pass" "$kc" >/dev/null
      local rc=0
      xcodebuild "$@" \
        CODE_SIGN_STYLE=Manual DEVELOPMENT_TEAM="$team" CODE_SIGN_IDENTITY="Apple Development" \
        PROVISIONING_PROFILE_SPECIFIER="$profile_uuid" build || rc=$?
      security lock-keychain "$kc" >/dev/null 2>&1 || true
      return "$rc"
    fi
  fi

  if [[ -n "${SSH_CONNECTION:-}" && -x "$paseo_bin" ]]; then
    # SSH cannot unlock the data-protection keychain; dispatch xcodebuild inside the GUI Paseo daemon session.
    "$repo_root/scripts/ios/xcodebuild_paseo.sh" "$apple_dir" "$derived" "$term_name" \
      "$@" -allowProvisioningUpdates build
  else
    xcodebuild "$@" -allowProvisioningUpdates build
  fi
}
