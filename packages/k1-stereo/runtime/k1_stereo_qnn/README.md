# K1 QNN stereo runner

Build and test through the pixi tasks from the repository root. The Qualcomm
QNN SDK (2.28) is licensed and external, so first point `QNN_SDK_ROOT` at its
root (the directory with `include/` and `lib/x86_64-linux-clang/`):

```sh
export QNN_SDK_ROOT=/path/to/qnn-sdk
pixi run -e k1-stereo-dev k1-stereo-runtime-test         # host unit + QNN CPU chain tests
pixi run -e k1-stereo-dev k1-stereo-runtime-integration  # QNN CPU engine + serial/pipeline replay
pixi run -e k1-stereo-cross k1-stereo-runtime-build      # aarch64 K1 runner + ELF checks
```

The cross build uses the conda `gxx_linux-aarch64` toolchain, links GCC, OpenMP
and C++ runtimes statically, and the verify step rejects GLIBC requirements
above 2.34. The runner loads the QNN 2.28 libraries at run time: put the target
SDK libraries on the dynamic loader path and configure the DSP search path for
the v73 skel before running on hardware.

`k1-stereo-runtime-test` runs the scalar tests and two QNN CPU graphs on a
generated `.rrd` streamed by `tools/rrd_replay.py`; the fixture uses
`--refine-model-lib` to load a generated refinement graph. The unit suite also
reads a shared X5 capture on the NAS (`X5_CAPTURE` in the Makefile; override it
for another copy). The x86 SDK libraries need libc++ and libc++abi, which the
k1-stereo feature installs. `k1-stereo-runtime-integration` builds a host
runner, checks all pixels on nine frames of the NAS walk recording (`WALK_RRD`)
with a real QNN CPU subtraction graph, compares the 13 `--depth-out` maps of
serial and pipelined replay (also after the `.rrd` round trip) and runs the
live loopback test below. The test graph only checks data flow.

Run the same scalar comparisons against the ARM NEON paths on the server with
`make test-arm` followed by
`OMP_NUM_THREADS=2 qemu-aarch64 ./test-arm`.
Emulation checks values only. Measure latency on hardware.

## Examples

```sh
pixi run -e k1-stereo-dev python ../../tools/rrd_replay.py --rrd walk.rrd | \
  ./k1_stereo_qnn replay --backend htp --context stereo.htp_ctx.bin \
  --x5 - --warmup 10 --max-frames 668 --threads 2 --pipeline \
  --input-norm raw255 --output-mode disparity --cpus 0,1,2 \
  --depth-out depth.k1dep --json-out stats.json
pixi run -e k1-stereo-dev python ../../tools/depth_to_rrd.py --stream depth.k1dep --out depth.rrd

./k1_stereo_qnn live --backend gpu --model-lib ./libstereo.so \
  --x5 192.168.127.10:7654 --duration 15 --pipeline --tee-listen 127.0.0.1:7655
```

Select htp, gpu or cpu and exactly one serialized context or generated model
library. Use a single graph with two dense inputs and one single-channel output.
Batch size is one. For ambiguous names, input zero is left. Check the tensor
order and encodings on stderr. Fixed-point I/O needs per-tensor scale and offset.

Inputs default to raw255. Other choices are unit01 and imagenet. Replay
replicates luma. Live RGB uses BT.601 limited range unless --luma-only is set.
Disparity is in output pixels. Values at or below 0.5 produce invalid depth
(zero). Use --output-mode depth for metre outputs. Replay --depth-out PATH
writes every depth map as a K1DEP001 stream with float32-metre payloads
(PROTOCOL.md); PATH can be a file, FIFO or /dev/fd/N. tools/depth_to_rrd.py
turns it into DepthImage frames on the robot_time and frame timelines, with
the rectified pinhole scaled to the output, in an .rrd.
Affinity defaults to 0,1,2. Cores 4 and 5 require --allow-reserved-cpus.
The thread count controls OpenMP preprocessing and depth conversion.

The packer checks all byte encodings at startup. It copies unscaled RGB rows
directly if every input byte maps to itself. Other full-size inputs use
lookup tables. Resizing keeps fractional samples until the final encode
for every tensor type, including signed and unsigned bytes.
The ARM path uses NEON for BT.601 conversion, interpolation and RGB stores.

## HTP power and profiling

Both contexts share the backend, device and power vote. SDK 2.28 exposes
the following DCVS V3 settings. Firmware controls the actual clocks.

| --perf-profile | DCVS | Mode | Bus and core |
| --- | --- | --- | --- |
| burst (default) | off | PERFORMANCE_MODE | fixed MAX |
| high | off | PERFORMANCE_MODE | fixed TURBO |
| balanced | on | ADJUST_UP_DOWN | MIN to NOM |
| power_saver | on | POWER_SAVER_MODE | MIN to SVS |

Fixed profiles request 40 microseconds sleep latency. Dynamic profiles
use the upper corner as the target. In replay, `--target-fps 60` sets a
minimum frame period. The default of zero leaves replay unthrottled.
Pacing waits count toward wall time and FPS. The pipeline finishes ready
outputs during the wait and can overlap work if execution exceeds the period.

Use `--profile-json ops.json` to profile the first measured frame after replay
warmup (frame 0 after rewind, or the first processed live pair). The file
contains the profile level and up to 30 slowest node events across both stages,
in descending order. Each entry includes identifier, stage, numeric QNN type
(404), unit (1) and value_us. Only microsecond node events qualify. A backend
that only exposes BASIC or cycle counters may yield an empty ops list.
If the backend rejects DETAILED profiling (including QNN status 6006),
the runner releases the handle and tries BASIC. If BASIC also fails, the
runner warns and executes without profiling. The JSON level reports the
last level reached, including disabled. Earlier stages retain their events.
An event query failure after a successful execution never repeats inference.
Profile creation, retries, event collection and writing count toward measured inference
and wall time. Omit the flag for throughput measurements.

## Prompted metric depth

```sh
pixi run -e k1-stereo-dev python ../../tools/rrd_replay.py --rrd walk.rrd | \
  ./k1_stereo_qnn replay --backend htp --x5 - \
  --context coarse.htp_ctx.bin --output-mode disparity \
  --refine-context zipdepth_prompt.htp_ctx.bin --refine-input-norm raw255 \
  --perf-profile balanced --target-fps 60 --pipeline --depth-out depth.k1dep
```

Set --output-mode depth if the coarse graph emits metres. The refiner
takes left RGB followed by a 256×192 single-channel prompt. Set
--refine-input-norm independently of --input-norm using the same choices
(default raw255). Replay has only luma, replicated into RGB. For standalone
use, pass the prompt graph as --context and supply --prompt-file with one
row-major 256×192 little-endian float32 map in metres, reused across frames.

The bridge resizes coarse depth by nearest pixel center and takes linearly
interpolated p2 and p98 of samples strictly between 0.15 and 10 metres.
It clips the normalized values to [0,1], maps invalid values to zero and
encodes the prompt using the tensor scale and offset. The final map is
output × (p98 − p2) + p2. An empty range yields zeros and a constant
range yields that depth. Dumps and statistics use the final resolution
(544×448 for ZipDepthPrompt). Prompted depth statistics use float bins
because the metric range can change every frame.

For ZipDepthPrompt exports that return raw logits, use
`--output-mode logits_sigmoid` standalone or `--refine-output-mode logits_sigmoid`
in a chain. The latter preserves the coarse depth or disparity selection.
The runner applies sigmoid before metric scaling. It precomputes sigmoid
in the output lookup table for 8-bit and 16-bit encodings and evaluates it
per pixel for float32. Leave these flags off for models with an in-graph sigmoid.

Both image packing steps count toward pre_p50_ms. Stage times
(stage1_p50_ms and stage2_p50_ms) cover the two graph calls. The bridge
time (bridge_p50_ms) includes coarse decoding through prompt encoding.
Inference includes both stages and the bridge. Final metric conversion
counts toward postprocessing. Total time includes the complete frame.

## Timing and counts

Serial execution remains the default. With `--pipeline`, one worker executes
QNN while the main thread finishes the previous output and packs the next
pair. Two sets of QNN buffers alternate. Wall time includes filling and
draining the pipeline. FPS is measured frames divided by wall seconds.
Total latency includes all queue waits after frame start, so its reciprocal
does not measure pipelined throughput.

Replay reads `--x5 -` (stdin), a file path, or `--x5 tcp:IP:PORT` (an X5
server). It caches the warmup pairs so non-seekable streams (stdin or TCP) still
start measured output at frame zero. Preprocessing includes X5 stream reads. Inference times synchronous graph
execution. Postprocessing includes depth conversion, statistics collection
and requested map writes. Wall time spans the loop including bookkeeping.
JSON formatting and header writing follow the loop. The median uses valid
pixels from all measured frames, with exact bins for 8/16-bit tensors and
12 retained mantissa bits for float32. Maps always retain float32 precision.

Live starts timing after calibration and buffer setup. A reader matches frames
within 2 ms. Serial mode replaces stale queued pairs. Pipeline mode waits
for a free slot and processes every matched pair. If processing falls behind,
TCP backpressure can increase camera latency. Dropped counts cover matched pairs
that did not run. Unpaired packets do not count. Wall time includes capture,
tee and queue drain. Total latency starts when the second packet of the pair arrives, before
tee forwarding. Replay total latency starts before the X5 stream read. Camera-to-depth latency
runs from the midpoint of the two hardware stamps through depth conversion.
For unsynchronized clocks, camera_clock_estimated is true and the estimate
uses a rolling minimum offset and the X5 reference's assumed 4 ms pipeline.
The loopback tee serves one client at a time and sends calibration and complete packets from client attachment.
A slow client can delay capture by up to 1 s per packet. A client that closes, resets
or misses the 1 s packet deadline is dropped with a warning. Capture and inference continue,
and the next client gets a fresh header and calibration. k1-slam-rs connects
once for the calibration only, then again to stream.

## Live stride and unbounded runs

```sh
./k1_stereo_qnn live --backend htp --context stereo.htp_ctx.bin --perf-profile balanced \
  --x5 192.168.127.10:7654 --tee-listen 127.0.0.1:7655 --stride 4 --duration 0
```

`--stride N` (default 1) runs inference on matched pairs 0, N, 2N and so on.
The tee still forwards every X5 packet. `--duration 0` runs until SIGINT or
SIGTERM, then drains the pipeline and writes the summary. A second signal
kills the process. Positive durations work as before.

With `--tee-listen`, the reader never waits for a pipeline slot. A newer
selected pair replaces one that has not started, so slow inference cannot
stall k1-slam-rs. These pairs count in `pairs_dropped` (selected minus
processed). Without a tee, `--pipeline` still processes every selected pair.
The summary also reports `stride`, `x5_packets_received`,
`tee_packets_forwarded`, `tee_clients` and `pairs_selected`.

The pair time is `left + (right - left) / 2` with signed division, the same
as `x5_t_ns` in k1-slam-rs. With a chrony-synced X5 this is k1-slam-rs
`robot_t_ns`. If the clock is estimated, stderr shows a warning, because the
raw stamps then do not match `robot_time`. The calibration also supplies the
rectified fy, cx and cy (CalibPayload offsets 330, 338 and 346; `.rrd` static
`Pinhole` and `cam_0{0,1}` `Transform3D`).

## K1DEP001 live depth stream

```sh
./k1_stereo_qnn live --backend htp --context stereo.htp_ctx.bin --perf-profile balanced \
  --x5 192.168.127.10:7654 --tee-listen 127.0.0.1:7655 --stride 4 --duration 0 \
  --depth-connect 127.0.0.1:7656 --depth-meter 125
```

`--depth-connect IPv4:port` sends K1DEP001 ([PROTOCOL.md](PROTOCOL.md)) as
raw little-endian uint16 codes (flags 0, no compression). After connecting,
the runner sends the 48-byte header. It carries fx, fy, cx and cy scaled to
the depth map with pixel-center alignment, the baseline, and the meter. Each
frame then carries the X5 pair `t_ns` and
`code = clamp(lroundf(z * meter), 1, 1023)`. Invalid or non-positive depth
gives 0. A dedicated thread sends frames from a one-slot mailbox. A newer
frame replaces an unsent one, so the network never blocks inference or the
tee. The sender connects in the background and retries every 0.5 s. A send
that stalls for 2 s drops the connection. Each connection gets a new header,
and `frame_idx` starts again at 0. The summary reports `depth_frames_sent`
and `depth_frames_dropped`.

`make test-live` (part of `make integration`) runs `test_live.py` with the
k1-stereo-dev Python, which reuses the `k1_stereo` X5 and K1DEP001 codecs. A fake X5 sends 24 pairs and one unpaired packet. The
test checks that the tee forwards all 49 packets byte for byte. With
`--stride 4`, exactly 6 pairs reach the QNN CPU graph. The receiver must get
the K1DEP001 header and 6 frames with the exact pair `t_ns` and every depth
code. The test covers serial and `--pipeline` runs, a SIGTERM stop with
`--duration 0`, a k1-slam-rs-style tee reconnect (the first client reads only
the calibration), `--duration 2`, and `replay --x5 tcp:IP:PORT --depth-out`
against the same fake X5.
