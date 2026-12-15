#!/bin/bash
# K1 slam-rs before/after timing (2026-12-15, Pablo's GO 12:45): CPU lane + Adreno GPU lane, ABAB, 3 reps,
# 60 s cool-down between runs. NO HTP/NPU. One process at a time, 1 Hz temps via k1dep_safe_run.py
# (abort CPU 97 / GPU 92 / NSP 94 C, kernel-error lines; GPU lane allows only the known CP AHB quirk).
set -u
K1=booster@192.168.1.86
LOGDIR=/home/pablo/.paseo/worktrees/26sr02x6/k1-stereo-depth/logs/k1_slamrs_2x_2026-12-15
mkdir -p "$LOGDIR"; SESSION=$LOGDIR/session.log
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=4"
D=/home/booster/k1-slamrs-2x
CLIP=/home/booster/k1-adreno-check/daytime_k1.clip
SHIM=/home/booster/k1-adreno-check/libadreno_headless_shim.so
ICD=/home/booster/k1-adreno-check/adreno_icd.json

say() { echo "$(date '+%F %T %Z') $*" | tee -a "$SESSION"; }

gate() {  # CPU <= 95, GPU <= 85, none of our processes; wait <= 600 s
  local t0=$SECONDS line
  while :; do
    line=$($SSH $K1 'c=0;g=0;n=0;for z in /sys/class/thermal/thermal_zone*; do ty=$(cat $z/type 2>/dev/null); v=$(cat $z/temp 2>/dev/null) || continue; case $ty in cpu*) [ $v -gt $c ] && c=$v;; gpuss*) [ $v -gt $g ] && g=$v;; nspss*) [ $v -gt $n ] && n=$v;; esac; done; o=$(ps -eo args | grep -c -E "[k]1-slam-rs|[k]1_stereo_qnn|[q]nn-net-run|[k]1-splat-probe"); echo "$c $g $n $o $(df --output=avail -BM / | tail -1) $(cut -d" " -f1-3 /proc/loadavg)"') || line=ssh_fail
    say "gate: cpu_mC gpu_mC nsp_mC ours free load = $line"
    if [ "$line" = ssh_fail ]; then say "STOP: ssh failed at gate"; exit 5; fi
    set -- $line
    if [ "$1" -le 95000 ] && [ "$2" -le 85000 ] && [ "$4" -eq 0 ]; then return 0; fi
    if [ $((SECONDS - t0)) -ge 600 ]; then say "GATE TIMEOUT (>10 min): stop and report"; exit 3; fi
    sleep 15
  done
}

run() {  # run <rep> <lane cpu|gpu> <build before|after>
  local rep=$1 lane=$2 build=$3 tag="r$1_$2_$3" envs mode
  if [ "$lane" = gpu ]; then
    envs="LD_PRELOAD=$SHIM VK_ICD_FILENAMES=$ICD NODEVICE_SELECT=1 SLAM_RS_RESERVED_CPUS=4,5"; mode=gpu
  else
    envs="SLAM_RS_RESERVED_CPUS=4,5"; mode=htp   # strict mode: any kgsl/adsprpc line aborts a CPU-lane run
  fi
  gate
  local cmd="env $envs python3 /home/booster/k1-stereo/k1dep_safe_run.py --mode $mode --max-s 120 -- $D/k1-slam-rs-$build replay --clip $CLIP --backend $lane --cpus 3,6,7 --no-video"
  say "CMD [$tag] $cmd"
  $SSH $K1 "$cmd" > "$LOGDIR/$tag.out" 2> "$LOGDIR/$tag.err"
  local rc=$?
  say "[$tag] rc=$rc $(grep -h '^\[safe\] {' "$LOGDIR/$tag.out" | grep -o '"aborted": [^,]*, "start".*' | cut -c1-260)"
  python3 - "$LOGDIR/$tag.out" <<'PY' | tee -a "$SESSION"
import json, sys, re
t = open(sys.argv[1]).read()
m = re.search(r'^\{\n.*?^\}', t, re.S | re.M)
if m:
    d = json.loads(m.group(0))
    print("  summary:", {k: d.get(k) for k in ("backend", "frames_in", "tracked", "resets", "errors", "wall_s", "max_achievable_hz", "track_mean_ms", "track_p50_ms", "track_p95_ms", "pose_drift_mm")})
PY
  if [ $rc -ne 0 ]; then say "STOP: [$tag] rc=$rc"; exit 1; fi
  say "cool-down 60 s"; sleep 60
}

say "=== slam-rs 2x K1 bench start (before=b6e116c7a after=9d03cc962)"
for rep in 1 2 3; do
  run $rep cpu before; run $rep cpu after
  run $rep gpu before; run $rep gpu after
done
say "=== bench done"
