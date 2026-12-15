# K1 QNN stereo runner

Build on pablo-dl-server from this directory with `make test verify`. Override
`SDK` and `CROSS` for other installations. The cross build links GCC, OpenMP
and C++ runtimes statically. It loads QNN 2.28 libraries at run time. Put the
target SDK libraries on the dynamic loader path and configure the DSP search
path for the v73 skel before running on hardware.

`make runner-host integration` builds a host runner and checks all pixels on
nine clip frames with a real QNN CPU subtraction graph. It also compares all
13 dumped maps and headers from serial and pipelined replay. The test graph only
checks data flow. The x86 SDK needs libc++, libc++abi and libunwind on
`LD_LIBRARY_PATH`. The unit suite uses the supplied NAS clip and X5 capture.

Run the same scalar comparisons against the ARM NEON paths on the server with
`make test-arm` followed by
`OMP_NUM_THREADS=2 pixi exec -s qemu-execve-aarch64 qemu-aarch64 ./test-arm`.
Emulation checks values only. Measure latency on hardware.

## Examples

```sh
./k1_stereo_qnn replay --backend htp --context stereo.htp_ctx.bin \
  --clip daytime_k1.clip --warmup 10 --max-frames 668 --threads 2 --pipeline \
  --input-norm raw255 --output-mode disparity --cpus 0,1,2 \
  --dump-dir maps --dump-frames 0,50,100,150,200,250,300,400,500,600 --json-out stats.json

./k1_stereo_qnn live --backend gpu --model-lib ./libstereo.so \
  --x5 192.168.127.10:7654 --duration 15 --pipeline --tee-listen 127.0.0.1:7655
```

Select htp, gpu or cpu and exactly one serialized context or generated model
library. Use a single graph with two dense inputs and one single-channel output.
Batch size is one. For ambiguous names, input zero is left. Check the tensor
order and encodings on stderr. Fixed-point I/O needs per-tensor scale and offset.
The HTP power request disables DCVS, selects PERFORMANCE_MODE at maximum
core and bus corners and requests 40 microseconds of sleep latency. The supplied
SDK has no BURST enum. Device firmware controls the clocks.

Inputs default to raw255. Other choices are unit01 and imagenet. Replay
replicates luma. Live RGB uses BT.601 limited range unless --luma-only is set.
Disparity is in output pixels. Values at or below 0.5 produce invalid depth
(zero). Use --output-mode depth for metre outputs. Dumps are row-major
little-endian float32 metres in depth_f0000.f32 and subsequent files. The
header.json file lists actual indices and the focal length in output pixels.
Affinity defaults to 0,1,2. Cores 4 and 5 require --allow-reserved-cpus.
The thread count controls OpenMP preprocessing and depth conversion.

The packer checks all byte encodings at startup. It copies unscaled RGB rows
directly if every input byte maps to itself. Other full-size inputs use
lookup tables. Resizing keeps fractional samples until the final encode
for every tensor type, including signed and unsigned bytes.
The ARM path uses NEON for BT.601 conversion, interpolation and RGB stores.

## Timing and counts

Serial execution remains the default. With `--pipeline`, one worker executes
QNN while the main thread finishes the previous output and packs the next
pair. Two sets of QNN buffers alternate. Wall time includes filling and
draining the pipeline. FPS is measured frames divided by wall seconds.
Total latency includes all queue waits after frame start, so its reciprocal
does not measure pipelined throughput.

Replay rewinds after warmup. Frame zero is always the first camera record.
Preprocessing includes clip and IMU reads. Inference times synchronous graph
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
tee forwarding. Replay total latency starts before the clip read. Camera-to-depth latency
runs from the midpoint of the two hardware stamps through depth conversion.
For unsynchronized clocks, camera_clock_estimated is true and the estimate
uses a rolling minimum offset and the X5 reference's assumed 4 ms pipeline.
The loopback tee sends calibration and complete packets from client attachment.
A slow client can delay capture. A stalled or disconnected tee fails the run.
