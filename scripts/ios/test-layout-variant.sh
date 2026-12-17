#!/usr/bin/env bash
# Compile and run the LayoutVariant table test with swiftc (on the Mac: ssh mac-mini, or MAC_HOST=<host> from Linux).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if ! command -v swiftc >/dev/null; then
    host=${MAC_HOST:-mac-mini}
    tmp=$(ssh "$host" mktemp -d)
    rsync -a "$here/LayoutVariant.swift" "$here/LayoutVariantTests.swift" "$here/test-layout-variant.sh" "$host:$tmp/"
    # ssh to the Mac mini can exit 0 after a remote failure: trust the printed result, not the exit status.
    result=$(ssh "$host" "PATH=/usr/bin:\$PATH bash '$tmp/test-layout-variant.sh' 2>&1; rm -rf '$tmp'")
    echo "$result"
    grep -q "cases passed" <<<"$result"
    exit
fi
out=$(mktemp -d)
swiftc -parse-as-library -o "$out/layout-variant-tests" "$here/LayoutVariant.swift" "$here/LayoutVariantTests.swift"
"$out/layout-variant-tests"
rm -rf "$out"
