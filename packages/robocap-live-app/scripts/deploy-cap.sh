#!/usr/bin/env bash
# Copy robocap-live (the robocap-cross build) and robocap-live-ctl to a cap's /root/robocap-live/test/, then restart the ctl on
# :8091 by the pid it recorded (never by name). DISPLAY_ASSET, when set, is copied as robocap-live-display-dataforge.rrd
# (dataforge.apis.robocap_live_display). The cap is reached through robocap-live's cap-env.sh (cap_ssh, robocap-ssh on PATH).
#
# Usage: deploy-cap.sh --cap a|b
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
live=$here/../robocap-live
[[ ${1:-} == --cap ]] && CAP=${2:-}
# shellcheck source=../../robocap-live/scripts/cap-env.sh
source "$live/scripts/cap-env.sh"
dest=$CAP_ROOT/test
[[ $(cap_ssh hostname) == "$CAP_HOSTNAME" ]] || { echo "the cap does not answer as $CAP_HOSTNAME" >&2; exit 1; }

robocap_live=$live/target/aarch64-unknown-linux-gnu/release/robocap-live
[[ -f $robocap_live ]] || { echo "missing $robocap_live: pixi run -e robocap-cross --frozen robocap-live-build-arm" >&2; exit 1; }
copy() { cap_ssh "mkdir -p $dest && cat > $dest/$2.new && chmod +x $dest/$2.new && mv -f $dest/$2.new $dest/$2" < "$1"; }
copy "$robocap_live" robocap-live
copy "$here/bin/robocap-live-ctl-arm64" robocap-live-ctl
[[ -z ${DISPLAY_ASSET:-} ]] || copy "$DISPLAY_ASSET" robocap-live-display-dataforge.rrd

cap_ssh "pid_file=/tmp/robocap-live-ctl.pid
if [ -f \$pid_file ] && [ \"\$(cat /proc/\$(cat \$pid_file)/comm 2>/dev/null)\" = robocap-live-ct ]; then kill -TERM \$(cat \$pid_file); sleep 2; fi
nohup $dest/robocap-live-ctl --port 8091 > /tmp/robocap-live-ctl.log 2>&1 < /dev/null &
echo \$! > \$pid_file; sleep 1; cat /tmp/robocap-live-ctl.log"
