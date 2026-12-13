#!/usr/bin/env bash
# run1.sh <tag> <bin> <label> <clipkey> <imu> <calib> <gt> <profile>: one native replay + metrics line
set -uo pipefail
H=/tmp/simplerecon-ios-web/mono-harden; E=/tmp/simplerecon-ios-web/mono-eval-a; C=/tmp/simplerecon-ios-web/mono-final/monorepo/packages/slam-rs/configs
TAG=$1 BIN=$2 L=$3 K=$4 IMU=$5 CAL=$6 GT=$7 PROF=$8
O=$H/runs/$TAG; mkdir -p $O
case $GT in M07) GT=/mnt/nas/ssd-8tb/scratch/simplerecon-ios-web/replay/msd-mgo07-30s/gt_poses.json;; M01) GT=$E/heldout/MGO01/gt.json;;
  M13) GT=$E/heldout/MGO13_sudden_movements/gt.json;; M14) GT=$E/heldout/MGO14_flickering_light/gt.json;; esac
export SLAM_IMU_LOOKAHEAD_MS=40
if [ $K = STEREO ]; then
  F=/tmp/simplerecon-ios-web/E5-slam-rs/fixture
  SLAM_IMU_LOOKAHEAD_MS=0 $BIN $C/msdmg_config.json $C/profiles/fast.json $F/calib_cam01.json $F/imu.csv $F/clip.json $F/frames_cam01_300.u8 300 2 2 300 $O/$L.csv 2> $O/$L.log
  same=$(python3 -c "
a=[l.split(',')[:9] for l in open('$O/$L.csv')][1:]; b=[l.split(',')[:9] for l in open('/tmp/simplerecon-ios-web/E5-slam-rs/native_cam2.csv')][1:]
print(str(a==b).lower())")
  echo "{\"label\": \"$L\", \"identical_to_E5_native_cam2\": $same}"; exit 0
fi
if [ $K = IPHONE ]; then I=/tmp/simplerecon-ios-web/mono-a/iphone; CLIP=$I/clip.json; FR=$I/cam0.u8; IMUP=$I/imu.csv; CALP=$H/data/$CAL
else CLIP=$E/data/clip_$K.json; FR=$E/data/f_$K.u8; IMUP=$E/data/$IMU; CALP=$H/data/$CAL; fi
N=$(python3 -c "import json;print(len(json.load(open('$CLIP'))['frame_t_ns']))")
T0=$(python3 -c "import json;print(json.load(open('$CLIP'))['frame_t_ns'][0])")
$BIN $C/msdmg_config.json $C/profiles/$PROF.json $CALP $IMUP $CLIP $FR $N 1 1 $N $O/$L.csv 2> $O/$L.log
pixi run --manifest-path $E/py/pixi.toml python -I $H/tools/metrics.py $O/$L.csv $GT --label $L --t0-ns $T0
