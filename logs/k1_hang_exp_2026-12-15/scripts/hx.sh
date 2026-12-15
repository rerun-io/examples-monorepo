#!/bin/bash
# HTP hang experiments: dl-server side driver (2026-12-15). Inference only; one NPU process at a time.
#   hx.sh deploy                 copy runner v5, logger v2, batch driver (rsync --bwlimit=1000, sha256 both ends)
#   hx.sh logger                 stop the old k1diag logger (own pids), archive its files, start logger v2
#   hx.sh batch B0 burst [start] run one batch; output streamed + timestamped into the local session log
#   hx.sh pull TAG               copy ~/k1diag/{kmsg,state,sessions}.log to logs/k1_hang_exp_2026-12-15/TAG/
#   hx.sh root 'CMD'             run CMD as root on the K1 (password from $K1_SUDO_PASSWORD via sudo -S; never printed)
set -euo pipefail
K1=booster@192.168.1.86
SSH="ssh -o ConnectTimeout=8 -o BatchMode=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=3"
L=/home/pablo/.paseo/worktrees/26sr02x6/k1-stereo-depth/logs/k1_hang_exp_2026-12-15
mkdir -p "$L"
log() { echo "$(date '+%F %T %Z') $*" | tee -a "$L/session.log"; }

case "$1" in
deploy)
  $SSH $K1 'mkdir -p ~/k1-hang'
  for f in k1_stereo_qnn_v5 k1diag2.py k1_hang_batch.py k1dep_safe_run.py; do
    rsync -a --bwlimit=1000 -e "$SSH" /tmp/k1hang/$f $K1:k1-hang/$f
    a=$(sha256sum /tmp/k1hang/$f | cut -c1-64); b=$($SSH $K1 "sha256sum ~/k1-hang/$f" | cut -c1-64)
    log "deploy $f local=$a k1=$b"; [ "$a" = "$b" ]
  done
  $SSH $K1 'chmod +x ~/k1-hang/k1_stereo_qnn_v5 ~/k1-hang/*.py' ;;
logger)
  $SSH $K1 'set -e; D=~/k1diag; old=$(ps -eo pid,args | awk "/[k]1diag.sh/{print \$1}"); kp=$(cat $D/kmsg.pid 2>/dev/null | cut -d" " -f1);
    [ -n "$old" ] && kill $old; [ -n "$kp" ] && kill $kp 2>/dev/null || true; sleep 1;
    ts=$(date +%Y%m%d-%H%M%S); for f in kmsg state; do [ -f $D/$f.log ] && mv $D/$f.log $D/$f.pre-hangexp-$ts.log; done;
    setsid -f python3 -u ~/k1-hang/k1diag2.py >/dev/null 2>&1 < /dev/null; sleep 3;
    ps -eo pid,args | grep "[k]1diag"; tail -2 $D/state.log' | tee -a "$L/session.log" ;;
batch)
  B=$2; P=$3; S=${4:-1}; X=${5:-}
  log "batch $B profile=$P start=$S: launching"
  set +e
  $SSH $K1 "python3 -u ~/k1-hang/k1_hang_batch.py --batch $B --profile $P --start $S $X" 2>&1 \
    | while IFS= read -r line; do echo "$(date '+%T') | $line"; done | tee -a "$L/$B.out"
  rc=${PIPESTATUS[0]}
  log "batch $B ssh exit rc=$rc"
  if ! ping -c 2 -W 2 192.168.1.86 >/dev/null; then log "K1 UNREACHABLE after batch $B (ping failed)"; exit 99; fi ;;
pull)
  T=$2; mkdir -p "$L/$T"
  for f in kmsg state sessions; do rsync -a --bwlimit=1000 -e "$SSH" $K1:k1diag/$f.log "$L/$T/$f.log" || true; done
  ( cd "$L/$T" && sha256sum *.log ) | tee -a "$L/session.log" ;;
root)
  [ -f ~/.secrets.env ] && set +u && . ~/.secrets.env && set -u
  [ -n "${K1_SUDO_PASSWORD:-}" ] || { echo "K1_SUDO_PASSWORD not set" >&2; exit 3; }
  printf '%s\n' "$K1_SUDO_PASSWORD" | $SSH $K1 "sudo -S -p '' sh -c $(printf '%q' "$2")" ;;
dyndbg)
  # $2 = on|off|status, $3 = match spec, e.g. 'module frpc_adsprpc' (from the R1 read-only check)
  C=/sys/kernel/debug/dynamic_debug/control
  case "$2" in
    on|off) M=${3:-frpc_adsprpc cdsprm cdsp_loader qcom_sysmon remoteproc}; op=$([ "$2" = on ] && echo +p || echo -p)
       cmds=""; for m in $M; do cmds="$cmds echo 'module $m $op' > $C;"; done
       log "dyndbg $2: $M"; "$0" root "$cmds grep -c ' =p' $C" | tee -a "$L/session.log" ;;
    status) "$0" root "grep ' =p' $C | wc -l; grep -iE 'adsprpc|fastrpc|cdsp' $C | grep -c ' =p'" | tee -a "$L/session.log" ;;
  esac ;;
*) echo "usage: hx.sh deploy|logger|batch B P [start] [extra]|pull TAG|root CMD|dyndbg on|off|status [match]" >&2; exit 2 ;;
esac
