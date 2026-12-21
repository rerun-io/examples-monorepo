#!/usr/bin/env bash
# Compile and run the ScreenShape table test with swiftc; without swiftc (Linux) it runs on MAC_HOST (default mac-mini).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if ! command -v swiftc >/dev/null; then
    host=${MAC_HOST:-mac-mini}
    tmp=$(ssh "$host" mktemp -d)
    rsync -a "$here/ScreenShape.swift" "$here/ScreenShapeTests.swift" "$here/test-screen-shape.sh" "$host:$tmp/"
    # ssh to the Mac mini can exit 0 after a remote failure: trust the printed result, not the exit status.
    result=$(ssh "$host" "PATH=/usr/bin:\$PATH bash '$tmp/test-screen-shape.sh' 2>&1; rm -rf '$tmp'")
    echo "$result"
    grep -q "cases passed" <<<"$result"
    exit
fi
out=$(mktemp -d)
swiftc -parse-as-library -o "$out/screen-shape-tests" "$here/ScreenShape.swift" "$here/ScreenShapeTests.swift"
"$out/screen-shape-tests"
rm -rf "$out"
