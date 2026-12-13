#!/usr/bin/env bash
# table.sh <tag> [fast|all]: run the subset (fast, default) or all 84 runs with $BIN, write runs/<tag>.jsonl, print the goal table
R=/tmp/simplerecon-ios-web/mono-r2/eval; TAG=$1; SET=${2:-fast}
if [ "$SET" = all ]; then J=$R/jobs_all.txt; else J=$R/jobs_fast.txt; fi
grep '^hard ' $J | cut -d' ' -f2- | xargs -P ${JOBS:-8} -L 1 $R/tools/run1.sh $TAG > $R/runs/$TAG.$SET.jsonl 2> $R/runs/$TAG.$SET.err
pixi run --manifest-path /tmp/simplerecon-ios-web/mono-eval-a/py/pixi.toml python -I $R/tools/goals.py $R/runs/$TAG.$SET.jsonl ${REF:-$R/results2.jsonl}
