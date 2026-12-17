# Offline K1 frontier replay

This standalone Rust crate reads one local K1 exoego:v2 recording. It decodes
only H.265 depth. It evaluates paths on a projected occupancy grid and writes
a derived Rerun layer. There is no connection to a robot or drive loop.

## Run

Use Rust 1.98.1, FFmpeg and the Rerun 0.46.1 CLI on PATH. From this directory
with a local Cargo target and an existing output directory, run

```sh
cargo test --locked
cargo clippy --all-targets -- -D warnings
cargo run --locked --release -- --input "$take" --output "$layer" --summary-json
rerun rrd merge "$take" "$layer" --output merged.rrd
```

The writer preserves the recording identity, video_time and frame_index.
It runs `rerun rrd optimize` before replacing the output. Use the canonical
viewer to see the source depth extension. For the layer alone, open a 2D
view at `/world/runs/k1_explore/map_2d` and a 3D view at `/world`.

## How to read the results

- Rig poses bracket each depth frame. The guard checks the incoming interval
  on an exact match and checks pose steps crossed between depth samples.
  The counts are rejected depth frames. Multiple frames can span one reset.
  The trace breaks on rejection. The fixed 14 m grid retains its history.
  Slow odometry drift and changes of world origin can still corrupt the map.
- The ground fit samples up to 512 below-camera points from each of seven
  frames. A seeded 3-point RANSAC uses a 15° gravity prior and a 5 cm inlier
  tolerance. Each surface needs at least 150 inliers and 10% of the window.
  After PCA refinement the search repeats below that surface to find a
  supported lower plane. The last fit persists if support disappears.
  Before the first fit, frames without support count as `no_ground`.
  `--z-floor` overrides fitting with a horizontal plane. `z_floor` in the
  summary is the initial height under the robot.
- The blue-grey grid shows the local fit. The accumulated mesh is a 2D
  projection at the current ground height under the robot. Teal denotes
  free cells, amber inflation and coral occupied cells. Unknown cells are
  absent from the mesh. `--obstacle-max-height` defaults to 1.50 m.
- Lime shows the shortest returned A* path by polyline length. Violet shows
  the first reachable nav-rs offer when it differs. The comparison uses
  `next_goals` order, including its fallback for goals within 0.25 m.
  Detections count all returned frontiers, attempts count offered goals,
  and successful plans count all reachable candidates. A plan does not
  establish foot support or safe clearance.
- Defaults sample every second pixel in both dimensions and evaluate every
  fifth depth frame starting at zero. Use `--pixel-stride`, `--plan-every`
  and `--max-frames` to change sampling. Step timings cover projection,
  fitting, integration and planning on evaluated frames. They exclude
  loading, decoding, logging and compaction. Final areas include frames
  after the last planning step.
