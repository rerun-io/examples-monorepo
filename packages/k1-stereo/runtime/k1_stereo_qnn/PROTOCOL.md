# K1DEP001 depth stream

`k1_stereo_qnn live --depth-connect IPv4:port` connects to a depth receiver
(for example `k1-slam-rs --depth-listen 127.0.0.1:7656` on the K1) and sends
this stream. All integers and floats are little-endian.

## Stream header (48 bytes)

The runner sends the header once per TCP connection, after it has the X5
calibration.

| Offset | Type | Name | Meaning |
|---:|---|---|---|
| 0 | `char[8]` | `magic` | `"K1DEP001"` |
| 8 | `u32` | `version` | `1` |
| 12 | `u32` | `width` | Depth width in pixels (for example 544) |
| 16 | `u32` | `height` | Depth height in pixels (for example 448) |
| 20 | `f32` | `fx` | Rectified left focal length x, scaled to `width` |
| 24 | `f32` | `fy` | Rectified left focal length y, scaled to `height` |
| 28 | `f32` | `cx` | Rectified left principal point x, scaled to `width` |
| 32 | `f32` | `cy` | Rectified left principal point y, scaled to `height` |
| 36 | `f32` | `baseline_m` | Stereo baseline in metres |
| 40 | `f32` | `meter` | Codes per metre (default 125: 1 code = 8 mm) |
| 44 | `u32` | `flags` | 0: uint16 codes. 1: float32 metres (replay `--depth-out` only). Other bits reserved. |

Intrinsics scale with pixel-center alignment, as the runner resamples images:
`fx' = fx * W / w` and `cx' = (cx + 0.5) * W / w - 0.5`. The same applies to
`fy` and `cy` with `H / h`.

## Depth codes

For each float32 depth `z` in metres:

- `!isfinite(z) || z <= 0` gives code 0 (invalid).
- Otherwise `code = clamp(lroundf(z * meter), 1, 1023)`. Positive depth never
  becomes 0. With `meter = 125`, codes 1 to 1023 cover 0.008 to 8.184 m.

A frame is row-major `uint16[width * height]`, for example
544 × 448 × 2 = 487,424 bytes.

## Frame (20-byte header + payload)

| Offset | Type | Name | Meaning |
|---:|---|---|---|
| 0 | `i64` | `t_ns` | X5 pair time in nanoseconds (see below) |
| 8 | `u32` | `frame_idx` | 0, 1, 2 … on this connection |
| 12 | `u32` | `flags` | Same value as the header `flags`. |
| 16 | `u32` | `payload_len` | Payload bytes (`width * height * 2` for raw codes) |
| 20 | `u8[payload_len]` | `payload` | Raw little-endian `uint16` codes |

## Timestamps

`t_ns = left + (right - left) / 2` over the two X5 hardware stamps, with
signed integer division toward zero. This is `x5_t_ns` in k1-slam-rs. With a
chrony-synced X5, k1-slam-rs uses it unchanged as `robot_t_ns`, so depth and
camera data share the `robot_time` timeline. The runner never sends
`CLOCK_MONOTONIC`. If the X5 clock is not synced, the runner warns on stderr,
because k1-slam-rs then adds an estimated offset that this stream does not
carry.

## Back-pressure and reconnects

A sender thread takes frames from a one-slot mailbox. A newer frame replaces
an unsent one, so a slow or absent receiver never stalls inference or
`--tee-listen`. The sender retries the connection every 0.5 s and drops a
connection whose frame send does not complete within 2 s. Each new connection starts
with a new header and `frame_idx` 0. The run summary counts
`depth_frames_sent` and `depth_frames_dropped`. Frames produced while no
receiver is connected count as dropped.

## Replay `--depth-out`

`k1_stereo_qnn replay --depth-out PATH` writes the same framing to a file,
FIFO or `/dev/fd/N`, once per run, for offline evaluation and tests. It writes
every frame in order (blocking writes, nothing dropped) with header and frame
`flags = 1`: each payload is row-major little-endian `float32` metres
(`width * height * 4` bytes, 0 or non-finite meaning invalid) and the header
`meter` is 1. Live receivers such as k1-slam-rs accept only `flags = 0` and
reject this variant. `tools/depth_to_rrd.py` (`k1_stereo.depth_stream`) reads
either variant and writes Rerun `DepthImage` frames to an `.rrd`.
