#!/bin/bash
# Stop the hang batch between sessions: freeze the driver first so it cannot start a new session,
# wait for the running session (safe runner + runner) to exit by itself, then end the driver.
set -u
d=$(ps -u booster -o pid=,args= | awk '/[k]1-hang\/k1_hang_batch\.py/{print $1}')
echo "driver=$d"
[ -n "$d" ] && kill -STOP $d && echo "driver frozen $(date +%T.%3N)"
r=""
for i in $(seq 1 90); do
  r=$(ps -u booster -o pid=,args= | awk '/[k]1_stereo_qnn_v5|[k]1dep_safe_run/{print $1}' | tr '\n' ' ')
  [ -z "$r" ] && break
  sleep 1
done
echo "runners left: [$r] after ${i}s"
if [ -z "$r" ] && [ -n "$d" ]; then
  kill -TERM $d; kill -CONT $d; sleep 1
  ps -p $d >/dev/null && echo "driver still alive" || echo "driver gone"
fi
tail -3 ~/k1diag/sessions.log
