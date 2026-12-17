#!/usr/bin/env bash
# Copy robocap-live and robocap-panel (from the robocap-cross build) to a cap's /root/robocap-live/test/, then restart
# robocap-panel on :8090 (or --port) with cap-local gRPC serving (:9877), .rrd saving, and RK3588 thermal caps.
# DISPLAY_ASSET, when set, is copied as robocap-live-display-dataforge.rrd (dataforge.apis.robocap_live_display).
# The cap is reached through robocap-live's cap-env.sh (cap_ssh, robocap-ssh on PATH).
#
# Usage: deploy-cap.sh --cap a|b [--port 8090]
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
live=$here/../robocap-live
PORT=8090
while [[ $# -gt 0 ]]; do
    case $1 in
        --cap) CAP=${2:?}; shift 2 ;;
        --port) PORT=${2:?}; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
# shellcheck source=../../robocap-live/scripts/cap-env.sh
source "$live/scripts/cap-env.sh"
dest=$CAP_ROOT/test
[[ $(cap_ssh hostname) == "$CAP_HOSTNAME" ]] || { echo "the cap does not answer as $CAP_HOSTNAME" >&2; exit 1; }

arm_dir=$live/target/aarch64-unknown-linux-gnu/release
robocap_live=$arm_dir/robocap-live
robocap_panel=$arm_dir/robocap-panel
[[ -f $robocap_live && -f $robocap_panel ]] || {
    echo "missing $robocap_live or $robocap_panel: pixi run -e robocap-cross --frozen robocap-live-build-arm" >&2
    exit 1
}
copy() { cap_ssh "mkdir -p $dest && cat > $dest/$2.new && chmod +x $dest/$2.new && mv -f $dest/$2.new $dest/$2" < "$1"; }
copy "$robocap_live" robocap-live
copy "$robocap_panel" robocap-panel
[[ -z ${DISPLAY_ASSET:-} ]] || copy "$DISPLAY_ASSET" robocap-live-display-dataforge.rrd

cap_ssh "set -e
pid_file=/tmp/robocap-panel-test.pid
if [ -f \$pid_file ] && [ \"\$(cat /proc/\$(cat \$pid_file)/comm 2>/dev/null)\" = robocap-panel ]; then
    kill -TERM \$(cat \$pid_file); sleep 2
fi
if [ \"$PORT\" = 8090 ] && [ -x $CAP_ROOT/bin/robocap-panel ]; then
    $CAP_ROOT/bin/robocap-panel stop || true
fi
display_flag=\"\"
if [ -f $dest/robocap-live-display-dataforge.rrd ]; then
    display_flag=\"--display $dest/robocap-live-display-dataforge.rrd\"
fi
nohup $dest/robocap-panel --port $PORT --root $CAP_ROOT --live-bin $dest/robocap-live \$display_flag \
    --grpc-server-port 9877 --save-dir /frodobots_disk/robocap-live-test --save-min-free-gib 4.0 \
    --max-a76-khz 1008000 --max-a55-khz 1008000 --max-npu-hz 500000000 --threads-a55 0-5 \
    > /tmp/robocap-panel-test.log 2>&1 < /dev/null &
echo \$! > \$pid_file; sleep 1; cat /tmp/robocap-panel-test.log"
