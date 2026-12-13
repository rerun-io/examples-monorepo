#!/usr/bin/env bash
# table.sh <tag> [bin]: run the whole regression table (8 in parallel), JSON lines to runs/<tag>.jsonl
H=/tmp/simplerecon-ios-web/mono-harden; TAG=$1; BIN=${2:-$H/target/release/replay_native}
grep -v '^#' $H/tools/jobs.txt | xargs -P 8 -L 1 $H/tools/run1.sh $TAG $BIN > $H/runs/$TAG.jsonl.tmp
sort $H/runs/$TAG.jsonl.tmp > $H/runs/$TAG.jsonl; rm $H/runs/$TAG.jsonl.tmp; cat $H/runs/$TAG.jsonl
