#!/bin/bash
# One phase-2 item on the K1, HTP only: gate -> transfer+sha256 -> 60 s idle -> gate -> 10-frame probe
# -> 90 s cool -> gate -> 668-frame burst replay -> 90 s cool. Stops at the first failure.
# usage: item.sh <tag> <local_ctx_path>
set -u
TAG=$1; LCTX=$2
K1=booster@192.168.1.86
LOGDIR=/home/pablo/.paseo/worktrees/26sr02x6/k1-stereo-depth/logs/k1_phase2_2026-12-15
mkdir -p "$LOGDIR"; LOG=$LOGDIR/$TAG.log; SESSION=$LOGDIR/session.log
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=4"
RCTX=/home/booster/k1-stereo/ctx/$(basename "$LCTX")
QENV='LD_LIBRARY_PATH=/opt/qcom/qirp-sdk/lib/aarch64-oe-linux-gcc11.2:/usr/lib/rfsa/adsp ADSP_LIBRARY_PATH="/opt/qcom/qirp-sdk/lib/hexagon-v73/unsigned;/opt/qcom/qirp-sdk/lib/aarch64-oe-linux-gcc11.2;/usr/lib/rfsa/adsp;/dsp/cdsp;/dsp/adsp"'
RUN="/home/booster/k1-stereo/bin/k1_stereo_qnn_v4 replay --backend htp --context $RCTX --clip /home/booster/slam-rs-speedup-test/daytime_k1.clip --cpus 0,1,2 --threads 2 --pipeline --input-norm imagenet --perf-profile burst"

say() { echo "$(date '+%F %T %Z') [$TAG] $*" | tee -a "$LOG" "$SESSION"; }
pause() { say "idle $1 s ($2)"; sleep "$1"; }

gate() {  # CPU <= 88, GPU <= 80, NSP <= 85, none of our processes running; wait <= 600 s
  local t0=$SECONDS line
  while :; do
    line=$($SSH $K1 'c=0;g=0;n=0;for z in /sys/class/thermal/thermal_zone*; do ty=$(cat $z/type); v=$(cat $z/temp); case $ty in cpu*) [ $v -gt $c ] && c=$v;; gpuss*) [ $v -gt $g ] && g=$v;; nspss*) [ $v -gt $n ] && n=$v;; esac; done; o=$(ps -eo args | grep -c -E "[k]1_stereo_qnn|[q]nn-net-run|[k]1-slam-rs|[k]1-splat-probe"); echo "$c $g $n $o $(cut -d" " -f1-3 /proc/loadavg)"') || line="ssh_fail"
    say "gate check: cpu_mC gpu_mC nsp_mC ours load = $line"
    if [ "$line" != ssh_fail ]; then
      set -- $line
      if [ "$1" -le 88000 ] && [ "$2" -le 80000 ] && [ "$3" -le 85000 ] && [ "$4" -eq 0 ]; then say "gate OK"; return 0; fi
    fi
    if [ $((SECONDS - t0)) -ge 600 ]; then say "GATE TIMEOUT (>10 min): stop and ask the coordinator"; exit 3; fi
    sleep 15
  done
}

say "=== item start: $LCTX ($(stat -c %s "$LCTX") B)"
[ "$(stat -c %s "$LCTX")" -le 9500000 ] || { say "ABORT: context > 9.5 MB"; exit 2; }
LSHA=$(sha256sum "$LCTX" | cut -d' ' -f1)
RSHA=$($SSH $K1 "sha256sum $RCTX 2>/dev/null | cut -d' ' -f1")
if [ "$RSHA" != "$LSHA" ]; then
  gate
  say "CMD rsync -a --bwlimit=1000 $LCTX $K1:$RCTX"
  rsync -a --bwlimit=1000 -e "$SSH" "$LCTX" "$K1:$RCTX" || { say "ABORT: rsync failed"; exit 2; }
  RSHA=$($SSH $K1 "sha256sum $RCTX | cut -d' ' -f1")
  say "sha256 local=$LSHA k1=$RSHA"
  [ "$RSHA" = "$LSHA" ] || { say "ABORT: sha256 mismatch"; exit 2; }
  pause 60 "post-transfer"
else
  say "context already on K1, sha256 match $LSHA"
fi

for phase in probe10 replay668; do
  gate
  if [ $phase = probe10 ]; then EXTRA="--max-frames 10"; MAXS=60; else EXTRA=""; MAXS=120; fi
  say "CMD [$phase] python3 ~/k1-stereo/k1dep_safe_run.py --mode htp --max-s $MAXS -- $RUN $EXTRA"
  $SSH $K1 "env $QENV python3 /home/booster/k1-stereo/k1dep_safe_run.py --mode htp --max-s $MAXS -- $RUN $EXTRA" 2>&1 | grep -v -E 'rpcmem_android.c' | tee -a "$LOG" > "$LOGDIR/$TAG.$phase.out"
  rc=${PIPESTATUS[0]}
  say "[$phase] rc=$rc"
  grep -h -E '^\{"mode"|^\[safe\] \{' "$LOGDIR/$TAG.$phase.out" | cut -c1-400 | tee -a "$SESSION" > /dev/null
  [ "$rc" -eq 0 ] || { say "STOP: $phase rc=$rc"; exit 1; }
  pause 90 "cool-down after $phase"
done
say "=== item done"
