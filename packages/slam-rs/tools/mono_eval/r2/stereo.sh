#!/usr/bin/env bash
# stereo.sh [bin]: stereo fixture (fast profile, lookahead 0) compared with E5 native_cam2.csv, first 9 columns
F=/tmp/simplerecon-ios-web/E5-slam-rs/fixture; C=/tmp/simplerecon-ios-web/mono-r2/monorepo/packages/slam-rs/configs; O=/tmp/simplerecon-ios-web/mono-r2/eval/runs/stereo; mkdir -p $O
BIN=${1:-/tmp/simplerecon-ios-web/mono-r2/target/release/replay_native}
SLAM_IMU_LOOKAHEAD_MS=0 $BIN $C/msdmg_config.json $C/profiles/fast.json $F/calib_cam01.json $F/imu.csv $F/clip.json $F/frames_cam01_300.u8 300 2 2 300 $O/r2.csv 2> $O/r2.log
python3 -c "
a=[l.split(',')[:9] for l in open('$O/r2.csv')][1:]; b=[l.split(',')[:9] for l in open('/tmp/simplerecon-ios-web/E5-slam-rs/native_cam2.csv')][1:]
print('stereo rows',len(a),len(b),'identical_to_E5_native_cam2', a==b)"
