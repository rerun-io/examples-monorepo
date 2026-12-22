# Native replay

Fixture inputs remain available through `replay --clip DIR --frames FILE`.
Build with `--features catalog` to read any `exoego:v2` segment of a Rerun catalog directly:
the segment states its own rig, calibration, IMU and clocks.

Build and run from the workspace root. `kornia-staging-patch-deps` writes the patched kornia
sources the build reads, so run it once per clone (`pixi run slam-rs-build` runs it for you).
Use `-e slam-rs` on Linux and `-e slam-rs-osx` on macOS; both declare dav1d.

```sh
pixi run -e kornia-staging kornia-staging-patch-deps
pixi run -e slam-rs bash -c 'cd packages/slam-rs && cargo build --release -p slam-rs-cli --features catalog,gpu-wgpu'
cd packages/slam-rs
target/release/slam-rs replay --catalog "$SLAM_RS_CATALOG_URL" \
  --dataset dataforge.full.msd-g2 --segment msd-g2__MGO_others__MGO07_mapping_easy --max-framesets 1596 \
  --config configs/msdmg_config.json --out slam_rs.csv --out-vio slam_rs_vio.csv --summary summary.json
```

To build without network later, fill the cargo registry once while online with
`pixi run -e slam-rs bash -c 'cd packages/slam-rs && cargo fetch --locked'` (after the patch step); `--offline`
then finds every crate, including aws-lc-rs, which a plain `--offline` build on a fresh registry cannot.

`--dataset` is the catalog dataset that holds the segment, under whatever name the catalog
gives it. `--config` is a VIO config JSON: the dataset's file in `configs/` (`slam.toml` maps
each dataset to one) runs as is. For a profile overlay, write the resolved text, e.g.
`pixi run -e slam-rs python -c "from slam_rs.config import load_slam_config as c; print(c().vio_config_text('dataforge.full.msd-g2', 'fast'))" > resolved-config.json`.
A segment that states no IMU noise or IMU time shift needs `--imu-noise` and `--imu-time-shift-ns`;
`--cameras` picks and orders cameras (default: every video camera), `--downscale` is an integer
area reduction of frames and intrinsics.

`--out` is the final trajectory and the optional `--out-vio` the raw VIO, both on the
clip's frameset clock. The final trajectory is the raw VIO re-anchored on the map's keyframes
(two-sided, `slam_rs::backend::reanchor`); with the back end off the two are equal.

`--backend` defaults to `auto`: the GPU frontend when the build has `gpu-wgpu` and
the host has a usable adapter, otherwise the CPU with one warning (the choice is
`slam_rs::select_backend`, shared with the Python tools). `--backend cpu` and
`--backend gpu` force a lane; `gpu` fails if it cannot run. The catalog mode needs no Python or local
fixture. `--config -` reads the resolved config from stdin.

`--guard on` (the default) matches the live and iOS apps: it delays the start until the IMU is calm, and
resets the estimator on divergence or, with several cameras, after 0.5 s of visual loss while moving. Poses
can be missing around both. `--guard off` runs the bare estimator, as the Python tools do; it then publishes
diverged poses too. With one camera, `off` also removes the shock suppression and the stationary hold. On the
GPU, `off` also turns on IMU lookahead, so do not compare the speed of `on` and `off` runs as the cost of the
guard. The summary JSON records the choice under `"guard"`.

To get the same numbers as the Python tools, `--guard off` is not enough. Pass the same resolved
profile (they default to `fast`; the files in `configs/` are `reference`), and compare `--out-vio` with
the gate, which scores the raw VIO. With `--downscale` above 1 the pixels can differ (see below), so the
poses can too.

The catalog build uses the Rerun 0.46.1 protocol/chunk crates without
DataFusion and static OpenH264. AV1 uses dav1d 1.2: `libdav1d.so.6` on Linux, found through the env's library
path that the conda toolchain writes into the binary, and `$CONDA_PREFIX/lib/libdav1d.6.dylib` on macOS (run the
binary under `pixi run -e slam-rs-osx` there). The build reads
its headers from `$CONDA_PREFIX/include` or `DAV1D_INCLUDE_DIR`; `SLAM_RS_DAV1D_LIB` names another library
at runtime. `pixi run -e robocap-cross slam-rs-cli-catalog-build` builds the ARM binary with
those headers, the aarch64 C++ compiler, and static libstdc++.

H.264 luma is copied as decoded, without range expansion. Limited-range AV1 luma expands to
full-range gray8 as the Python feed does. `--downscale` above 1 area-reduces raw luma with no range
expansion, as robocap-live does (RoboCap replays use `--cameras left_front,right_front,left,right --downscale 3`).
The loader checks codec, resolution, camera matching and IMU timing. It undoes the catalog's
applied time shift for both streams, then uses `Calibration::from_catalog_parts`.

Replay starts at the segment's beginning. `--max-framesets` limits complete
framesets, with at most one 64-chunk fetch batch of encoded video over-read.
Decoding starts at the first keyframe; interior seeking is not supported.
All selected gray8 images are in RAM before the existing replay clock starts.
Budget roughly `framesets * sum(camera width * height)` bytes plus encoded
input and IMU: a 1,596-frame G2 clip uses about 1.83 GiB of gray8. `load_s`
includes catalog fetch, calibration, association, IMU pairing and decoding;
`setup_s`, replay timing, CSV and summary fields retain their existing meanings.

The ignored read-only catalog contract test compares timestamps, IMU and every
pixel against a Python fixture. It requires exact G2 pixels and reports the
RoboCap luma differences:

```sh
SLAM_RS_CATALOG_URL=rerun+http://host:51235 \
SLAM_RS_TEST_FIXTURE=/path/to/fixture-starting-at-frame-zero \
SLAM_RS_TEST_OUTPUT=/tmp/catalog-pixels \
cargo test --offline --release -p slam-rs-cli --features catalog \
  catalog_inputs_match_python_fixture -- --ignored --nocapture
```

It requires `frames.u8` or `frames.u8.xz` and `xz` for the latter. No catalog
registration or server mutation is performed.
