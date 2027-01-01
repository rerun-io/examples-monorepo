"""A synthetic exoego:v2 recording: a textured picture in front of a row of cameras, with or without a lens."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import torch

WIDTH: int = 320
HEIGHT: int = 240
FPS: float = 30.0
K_MATRIX: np.ndarray = np.array([[260.0, 0.0, 158.0], [0.0, 262.0, 121.0], [0.0, 0.0, 1.0]])
LENS: tuple[float, ...] = (-0.25, 0.08, 1e-3, -5e-4, 0.01)


def picture(camera: int, frame: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The colour that a camera without a lens sees at pixel coordinates (centres at integers): smooth, per camera, moving."""
    waves = [np.sin(x / 23.0 + camera), np.cos(y / 19.0 + frame * 0.2), np.sin((x + y) / 31.0 + camera + frame * 0.1)]
    return (127.5 + 100.0 * np.stack(waves, axis=-1)).astype(np.uint8)


def through_lens(camera: int, frame: int, lens: tuple[float, ...] | None) -> np.ndarray:
    """The frame that a camera with this lens records."""
    x, y = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
    if lens is not None:
        straight = cv2.undistortPoints(np.stack([x, y], axis=-1).reshape(-1, 1, 2), K_MATRIX, np.array(lens), P=K_MATRIX).reshape(HEIGHT, WIDTH, 2)
        x, y = straight[..., 0], straight[..., 1]
    return picture(camera, frame, x, y)


def write_segment(path: Path, *, frames: int = 24, noise: tuple[int, ...] = (), lens: tuple[float, ...] | None = LENS) -> None:
    """Three cameras half a metre apart; the videos of the cameras in ``noise`` are random pixels."""
    from dataforge import schema
    from dataforge.logging_toolkit import log_camera_node, log_rig_node, log_video_stream
    from simplecv.camera_parameters import BrownConradyDistortion, Extrinsics, Intrinsics, PinholeParameters
    from simplecv.catalog_layers import atomic_recording
    from simplecv.video_encoder import encode_h264

    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as scratch, atomic_recording(path, application_id="synthetic", recording_id="synthetic") as recording:
        recording.log("/world", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)
        recording.send_property("capture", rr.AnyValues(fps=FPS))
        for rig in range(3):
            camera = PinholeParameters(
                name=f"cam{rig}",
                intrinsics=Intrinsics(camera_conventions="RDF", k_matrix=K_MATRIX, width=WIDTH, height=HEIGHT),
                extrinsics=Extrinsics(world_R_cam=np.eye(3), world_t_cam=np.array([0.5 * rig, 0.0, 0.0])),
                distortion=None if lens is None else BrownConradyDistortion(*lens),
            )
            log_rig_node(recording, rig, reference=None, num_cameras=1, kind="exo")
            log_camera_node(recording, rig, 0, camera, name=f"cam{rig}", kind="rgb", image_plane_distance=0.1)
            video = np.stack([through_lens(rig, f, lens) for f in range(frames)])
            if rig in noise:
                video = rng.integers(0, 256, video.shape, dtype=np.uint8)
            mp4 = encode_h264(torch.from_numpy(video).permute(0, 3, 1, 2), FPS, Path(scratch) / f"{rig}.mp4", quality=8)
            times = np.round(np.arange(frames) * 1e9 / FPS).astype(np.int64)
            log_video_stream(recording, mp4, schema.video_path(rig, 0), times_ns=times, frame_indices=np.arange(frames, dtype=np.int64))
