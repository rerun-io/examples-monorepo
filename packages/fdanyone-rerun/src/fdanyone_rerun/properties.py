"""The run's recording properties, sent as soon as each value exists: what upstream's ``metadata.json`` and
``cameras.json`` and the app's summary table held, in the recording itself (``property:<group>:<field>`` columns of
the segment table).

Groups: ``input`` (the video and the clip window), ``capture`` and ``episode`` (MAMMA's, which rig readers read),
``generation`` (the denoiser), ``timing`` (seconds per stage) and ``person`` (the 4D person's training).
"""

from pathlib import Path

import rerun as rr

from fdanyone.io import sha256_file
from fdanyone_rerun.catalog import SCHEMA, ViewPose, view_pose
from fdanyone_rerun.outputs import CameraRig, RunMetadata
from fdanyone_rerun.person4d import PersonSummary

MODEL: str = "4DAnyone-Turbo (FP8 W8A8, 4 steps)"


def send_input(recording: rr.RecordingStream, *, video: Path, references: tuple[Path, ...], clip: str, run_id: str, start_time: float) -> None:
    """``input``: the source video and the reference videos (name and SHA-256), the clip name and the clip's start; at the start of the run."""
    recording.send_property(
        "input",
        rr.AnyValues(
            video=video.name,
            video_sha256=sha256_file(video),
            reference_videos=[path.name for path in references],
            reference_videos_sha256=[sha256_file(path) for path in references],
            clip=clip,
            run_id=run_id,
            start_time_s=start_time,
        ),
    )


def send_views(recording: rr.RecordingStream, *, metadata: RunMetadata, rig: CameraRig, clip: str) -> None:
    """``capture``, ``episode`` and ``generation``: the generated rig and how it was made; once the views exist."""
    poses: list[ViewPose] = [view_pose(camera.world_T_cam) for camera in rig.cameras]
    generation = metadata.generation
    first = rig.cameras[0]
    recording.send_property(
        "capture",
        rr.AnyValues(
            num_cameras=len(rig.cameras),
            num_frames=metadata.input.num_frames,
            fps=float(metadata.input.frame_rate),
            schema=SCHEMA,
            resolution=f"{first.image_width}x{first.image_height}",
            video_source="4DAnyone-Turbo generated H.264 (packets as generated, no re-encode)",
        ),
    )
    recording.send_property("episode", rr.AnyValues(num_people=1, body_source=metadata.motion.method.lower(), collection=clip, sequence=metadata.input.filename))
    recording.send_property(
        "generation",
        rr.AnyValues(
            generator="4danyone",
            model=MODEL,
            seed=generation.seed,
            inference_steps=generation.inference_steps,
            attention_backend=generation.attention_backend,
            num_views=len(rig.cameras),
            view_yaws_deg=[pose.yaw_deg for pose in poses],
            view_pitches_deg=[pose.pitch_deg for pose in poses],
            layer_pitches_deg=sorted({round(pose.pitch_deg) for pose in poses}),
            peak_vram_allocated_bytes=generation.peak_vram_allocated_bytes,
            peak_vram_reserved_bytes=generation.peak_vram_reserved_bytes,
        ),
    )


def send_timing(recording: rr.RecordingStream, seconds: dict[str, float]) -> None:
    """``timing``: wall seconds per stage so far (sent again, whole, after every stage)."""
    values: rr.AnyValues = rr.AnyValues()
    for name, value in seconds.items():
        values = values.with_component_from_data(f"{name}_s", round(value, 3))
    recording.send_property("timing", values)


def send_person(recording: rr.RecordingStream, summary: PersonSummary) -> None:
    """``person``: the 4D person's training and its Animated SOG."""
    recording.send_property(
        "person",
        rr.AnyValues(
            steps=summary.steps,
            it_per_s=round(summary.it_per_s, 2),
            gaussians=summary.rows,
            asog_gaussians=summary.asog_rows,
            asog_bytes=summary.asog_bytes,
            peak_gpu_bytes=summary.peak_gpu_bytes,
        ),
    )
