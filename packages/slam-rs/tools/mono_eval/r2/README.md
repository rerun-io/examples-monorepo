# mono_eval/r2: round-2 regression commands (copies; they run from /tmp/simplerecon-ios-web/mono-r2/eval)

The metric code is the independent evaluator's `ev.py` (mono-harden-eval, not copied here), with honesty
criteria E1 (aligned error > 1 m), E2 (speed > 5 m/s), E3 (drift > 5 cm while ground truth is still).

- `table.sh <tag> [fast|all]`: native replay of the 27-run subset (`jobs_fast.txt`) or the 84 runs, then `goals.py`.
- `threeway.py <r2.jsonl> <results2.jsonl>`: previous / hardened / r2 on the 84 runs.
- `stereo.sh`: stereo fixture against E5 `native_cam2.csv` (must stay identical).
- `node_r2.sh mine <label>`: wasm (node) replay of one run for parity with native.
- `imustat.py <imu.csv>`: the guard's binned 0.5 s IMU statistics, to see which test a stretch passes.
- `build_wasm.sh`: +simd128 wasm, wasm-bindgen --target web, wasm-opt -O3 into /tmp/simplerecon-ios-web/mono-r2/pkg.
