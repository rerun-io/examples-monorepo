#!/usr/bin/env bash
# Host-side Swift unit test for PassthroughHitPolicy (no iOS SDK required).
set -euo pipefail
APPLE="$(cd "$(dirname "$0")/.." && pwd)"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/main.swift" <<'SWIFT'
import Foundation

// Transparent background tap with no modal open must pass through to the viewer below.
assert(PassthroughHitPolicy.shouldPassThrough(hasPresentedController: false, hitIsWindowOrRoot: true))
// Tap on the top bar or a UIKit-hosted Picker(.menu) dropdown outside the 46pt bar must NOT pass through.
assert(!PassthroughHitPolicy.shouldPassThrough(hasPresentedController: false, hitIsWindowOrRoot: false))
// Tap anywhere while a modal sheet (SettingsSheet) is presented must NOT pass through.
assert(!PassthroughHitPolicy.shouldPassThrough(hasPresentedController: true, hitIsWindowOrRoot: true))
assert(!PassthroughHitPolicy.shouldPassThrough(hasPresentedController: true, hitIsWindowOrRoot: false))
print("PassthroughHitPolicy tests: OK")
SWIFT
swiftc "$APPLE/Shared/PassthroughHitPolicy.swift" "$TMP/main.swift" -o "$TMP/test_passthrough"
"$TMP/test_passthrough"
