#!/usr/bin/env bash
# Run screen-shape.test.html (the page's layout logic, viewer/screen-shape.js) in headless Chromium via playwright-cli.
# CI has no JavaScript runtime; run this after changing screen-shape.js or how viewer.html uses it.
set -euo pipefail
pkg=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
python3 -m http.server "$port" --bind 127.0.0.1 --directory "$pkg" >/dev/null 2>&1 &
server=$!
session="screen-shape-test-$$"
trap 'playwright-cli -s="$session" close >/dev/null 2>&1 || true; kill "$server"' EXIT
sleep 1
playwright-cli -s="$session" open "http://127.0.0.1:$port/tests/screen-shape.test.html" >/dev/null
for _ in $(seq 50); do
    title=$(playwright-cli -s="$session" --raw eval "document.title" | tr -d '"')
    [[ $title == running ]] || break
    sleep 0.2
done
echo "$title"
[[ $title == PASS* ]]
