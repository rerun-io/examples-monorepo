"""Train TRiGS (recipes/open4dgs-trigs-src) in memory on a catalog clip.

What the trainer gets:
- cameras: every clip camera, ``CameraConfig.from_matrices`` with viewmats = inverse of ``clip.world_T_cam`` (world ->
  camera, OpenCV RDF), per-camera K and sizes (MAMMA mixes sizes);
- frames: ``gt_images_per_frame[f][c]``, uint8 HWC views of the clip frames, on the GPU when the training cameras'
  frames and masks fit ``RESIDENT_FREE_FRACTION`` of the free GPU memory (``trainer_frames``), else on the CPU (the
  trainer then copies each camera per step). The held-out cameras get a BLACK
  placeholder frame and an all-zero mask, so their pixels never reach the trainer; they are also listed in
  ``config.holdout_views`` so the trainer never samples them, and its in-loop eval is off (tb_stats_every=0);
- masks: ``gt_alphas_per_frame[f][c]`` float32 in [0, 1] (on the same device as the frames) with ``masked_rgb_loss=True`` and ``masked_rgb_composite=True``
  on a BLACK background: the trainer composites its (premultiplied) render over black and supervises the full frame
  against ``gt * mask`` (person matted onto black), plus two alpha terms normalised by the full frame:
  ``lambda_alpha_outside_mask`` (alpha outside the mask -> 0) and ``lambda_alpha_mask`` (BCE of alpha to the mask);
- init: ``InitCloud.to_trigs_mapping()`` through ``build_canonical_from_npz``;
- compensations (all off by default, as in TRiGS): a per-camera appearance affine, learned per-camera time offsets,
  rolling-shutter readout (``CameraConfig.rs_signs`` carries each camera's direction and readout share), and the
  dataset's own per-camera capture times (``gt_times_per_frame``). Held-out cameras get no learned value: their
  affine stays the identity and their offset the gauge value (``TrainedClip.render``).
"""

import dataclasses
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import torch
from jaxtyping import Float32, Float64
from numpy import ndarray
from serde import serde
from serde.json import from_json, to_json
from simplecv.catalog_layers import atomic_write
from torch import Tensor, nn
from trigs.core import losses as trigs_losses
from trigs.core.camera import CameraConfig
from trigs.core.trainer import TrigsTrainer, TrigsTrainingConfig
from trigs.init.from_colmap import build_canonical_from_npz

from open4dgs.catalog_clip import MultiViewClip
from open4dgs.cropped import CroppedFrame, CroppedStack
from open4dgs.init_cloud import InitCloud
from open4dgs.prior import MonoPriorLoss
from open4dgs.trigs_trainer import HostSizedCameraConfig, Open4dgsTrainer

GSPLAT_NEAR_M: float = 0.01
"""gsplat's own near plane."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class TrainConfig:
    """The trainer settings we expose; everything else keeps the TRiGS default."""

    steps: int = 5000
    """Optimizer steps. Run C on the RTX 5090 (2026-11-26): 2.5k = 30 s, 21.95 dB / LPIPS 0.215; 5k = 60 s, 22.46 dB / 0.180;
    12.5k = ~150 s, 22.96 dB / 0.149; 25k = 306 s, 23.12 dB / 0.140."""
    schedule_steps: int | None = None
    """Length of the schedule the run follows, when it stops before its end: the learning-rate decay (TRiGS
    ``lr_decay_steps``), the relocation stop (a fraction of it) and the MoGe-2 prior schedule (``PriorConfig.at_steps``)
    keep the horizon of a ``schedule_steps`` run and training stops at ``steps``. None = ``steps``. Run C (Spark, prior
    on, stride 2, 2026-11-27): 20,000 steps of the 25,000 schedule lose 1.6 % LPIPS held out, a schedule compressed to
    18,000 steps 4.8 % (more than 18,000 steps of the 25,000 schedule, 3.4 %)."""
    schedule_start: int = 0
    """Steps of the schedule that an earlier run took, when this one goes on from its model (``train_clip(start=...)``): the learning
    rate and the degree of the colour by direction go on from there. Adam's moments start anew."""
    cameras_per_step: int = 4
    """Cameras rendered per optimizer step (TRiGS ``batch_cameras``); cost per step scales with it."""
    sh_degree: int = 3
    """Maximum spherical-harmonics degree (TRiGS warms it up from 0 over 3,000 steps)."""
    ssim_lambda: float = 0.2
    """D-SSIM weight in the RGB loss."""
    lambda_lpips: float = 0.0
    """Weight of LPIPS (VGG) beside L1 and D-SSIM, on the pixels that the step renders (every second one with
    ``pixel_stride=2``), black outside the mask."""
    lambda_alpha_outside_mask: float = 0.1
    """Alpha outside the person mask pushed to 0."""
    lambda_alpha_mask: float = 0.5
    """Alpha-to-mask BCE."""
    outside_mask: Literal["black", "ignore"] = "black"
    """What pixels outside the mask must show: ``black`` (a person matted onto black) or nothing in particular
    (``ignore``: they add no colour loss, as for the holes of a room's picture, but an SSIM window across the mask's edge
    still reads them up to 10 rendered pixels away, 20 of the image with ``pixel_stride=2``; set both alpha weights to 0
    with it)."""
    relocate_start_step: int = 1000
    """First step of MCMC relocation (TRiGS default 1000)."""
    lr_means: float = 1.6e-4
    """Start learning rate of the centres, times the scene extent (TRiGS default); lower it when the init lies on the surface."""
    seed: int = 0
    """Trainer seed (camera/frame sampling)."""
    log_every: int = 25
    """Scalar logging interval (loss/*)."""
    pixel_stride: Literal[1, 2] = 2
    """Strided pixel sampling (PennyGS 3.4, default on; 1 = full images): each step renders and supervises one pixel of every 2x2 block, cycling the
    offset so every pixel is supervised once every four steps (steps whose cameras do not share one time render full size);
    the MoGe-2 prior reads the same pixels."""
    adam_moments: Literal["fp32", "bf16"] = "bf16"
    """Adam moment storage: ``fp32`` (torch.optim.Adam) or ``bf16`` (HiGS 4.3: bfloat16 moments, stochastically rounded,
    one fused Triton kernel per parameter; ``open4dgs.adam_bf16``)."""
    fused_loss: bool = True
    """Photometric loss as one ``torch.compile``d function per camera (PennyGS 3.5's single pass; same maths, Triton
    kernels compiled at the first step)."""
    fused_deform: bool = True
    """TRiGS's per-step row gather + Bezier deform + rasterizer-input prep as one ``torch.compile``d function
    (``open4dgs.fused_deform``; same maths, a few fused kernels instead of ~750 launches per step)."""
    fused_regularisers: bool = True
    """TRiGS's per-step regularisers (motion, rigid, opacity, sigma floor, scale) as one ``torch.compile``d function
    (``open4dgs.fused_regularisers``, recipe patch 0013's seam; dynamic rows as a mask, no host sync)."""
    resident_frames: bool = True
    """Keep the training frames and masks on the GPU for the run when they fit (``resident_device``); off = the CPU path
    (the trainer copies each camera's frame and mask every step)."""
    learn_appearance: bool = False
    """Per-camera exposure / white-balance affine (TRiGS ``learn_camera_appearance``): the loss sees ``render * gain + bias``
    per channel; gain clamped to [0.5, 2], bias to [-0.25, 0.25]; L2 pull to the identity (weight 1e-2)."""
    learn_time_offsets: bool = False
    """Learned per-camera time offset added to each camera's capture time (TRiGS ``learn_camera_time_offsets``), from
    ``time_offset_warmup_steps`` on; zero-mean over the cameras (gauge), clamped to ``time_offset_clamp_ms``."""
    time_offset_warmup_steps: int = 8000
    """First step at which the learned offsets enter the render time (TRiGS default 8,000)."""
    time_offset_clamp_ms: float | None = None
    """Bound of each offset, ms; None = half a frame period at the clip fps (TRiGS: 8.3 ms = half a frame at 60 fps)."""
    rs_readout_ms: tuple[float, ...] = ()
    """Rolling-shutter readout, ms over the image: empty = global shutter (off); one value for every camera, or one per
    clip camera (clip order, held-out cameras included). A camera with 0 is global shutter."""
    rs_axis: Literal["row", "column"] = "row"
    """Readout axis in the delivered image: ``row`` (landscape, lines top to bottom) or ``column``."""
    rs_sign: tuple[float, ...] = (1.0,)
    """Readout direction per camera (one value for all, or one per clip camera): +1 = the first row / column is read
    first, -1 = the last. Capture time of line s: t + sign * readout * (s / S - 0.5) (trigs.capture_timing)."""

    def __post_init__(self) -> None:
        if self.horizon < self.schedule_start + self.steps:
            raise ValueError(f"schedule_steps ({self.schedule_steps}) must be at least schedule_start + steps ({self.schedule_start} + {self.steps})")
        if any(r < 0.0 for r in self.rs_readout_ms):
            raise ValueError(f"rs_readout_ms must be >= 0, got {self.rs_readout_ms}")
        if any(s not in (-1.0, 1.0) for s in self.rs_sign):
            raise ValueError(f"rs_sign entries must be +1 or -1, got {self.rs_sign}")
        if not self.rs_sign:
            raise ValueError("rs_sign needs one value or one per camera")

    @property
    def horizon(self) -> int:
        """Steps of the schedule (``schedule_steps``, else ``steps``)."""
        return self.schedule_steps if self.schedule_steps is not None else self.steps

    def rs_signs(self, num_cameras: int) -> tuple[float, ...] | None:
        """``CameraConfig.rs_signs``: sign * readout / max readout per camera (TRiGS takes one readout and scales it by
        the per-camera sign); None when every camera is global shutter."""
        if not self.rs_readout_ms or max(self.rs_readout_ms) == 0.0:
            return None
        readouts: tuple[float, ...] = _per_camera(self.rs_readout_ms, num_cameras, "rs_readout_ms")
        signs: tuple[float, ...] = _per_camera(self.rs_sign, num_cameras, "rs_sign")
        peak: float = max(readouts)
        return tuple(sign * readout / peak for sign, readout in zip(signs, readouts, strict=True))

    def to_trigs(self, fps: float, keyframe_step: int, holdout_positions: tuple[int, ...]) -> TrigsTrainingConfig:
        """The TRiGS config for this run."""
        clamp_ms: float = self.time_offset_clamp_ms if self.time_offset_clamp_ms is not None else 500.0 / fps
        return TrigsTrainingConfig(
            n_steps=self.steps,
            lr_decay_steps=self.schedule_steps if self.schedule_steps is not None else 0,
            lr_schedule_total_steps=self.horizon if self.schedule_start else 0,
            lr_schedule_offset_steps=self.schedule_start,
            sh_warmup_step_offset=self.schedule_start,
            fps=fps,
            keyframe_stride=keyframe_step,
            batch_cameras=self.cameras_per_step,
            ssim_lambda=self.ssim_lambda,
            masked_rgb_loss=True,
            masked_rgb_composite=self.outside_mask == "black",
            masked_rgb_bg_color=(0.0, 0.0, 0.0),
            lambda_alpha_outside_mask=self.lambda_alpha_outside_mask,
            lambda_alpha_mask=self.lambda_alpha_mask,
            relocate_start_iter=self.relocate_start_step,
            lr_means=self.lr_means,
            holdout_views=holdout_positions,
            train_seed=self.seed,
            tb_log_every=self.log_every,
            tb_stats_every=0,
            viewer_snapshot_every=0,
            verbose=False,
            learn_camera_appearance=self.learn_appearance,
            learn_camera_time_offsets=self.learn_time_offsets,
            camera_time_offset_warmup_steps=self.time_offset_warmup_steps,
            camera_time_offset_clamp_s=clamp_ms / 1000.0,
            rs_readout_ms=max(self.rs_readout_ms, default=0.0),
            rs_axis=self.rs_axis,
        )


def _per_camera(values: tuple[float, ...], num_cameras: int, name: str) -> tuple[float, ...]:
    """One value broadcast to every camera, or exactly one per camera."""
    if len(values) == 1:
        return values * num_cameras
    if len(values) != num_cameras:
        raise ValueError(f"{name} has {len(values)} values for {num_cameras} cameras (give one, or one per camera)")
    return values


@dataclass(frozen=True, slots=True)
class CameraCompensation:
    """One camera's nuisance parameters: ``render * gain + bias`` per channel, rendered at ``capture time + offset_s``."""

    gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_s: float = 0.0


LEGACY_KEYFRAME_STEP: int = 3
"""Keyframe step assumed for a checkpoint without ``meta`` (written before it existed): the body-init default."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CheckpointMeta:
    """What a checkpoint holds beside its tensors: everything needed to rebuild the trained model exactly
    (``TrainedClip.from_params``). ``TrainedClip.save`` writes it as JSON under the key ``meta``."""

    train: TrainConfig
    sh_degree: int
    fps: float
    num_frames: int
    keyframe_step: int
    holdout_positions: tuple[int, ...]
    """Held-out cameras, as indices into the clip cameras (TRiGS ``holdout_views``)."""
    render_depth: bool
    """The trainer rendered ``RGB+ED`` (the MoGe-2 prior was on)."""
    world_T_cam: Float32[ndarray, "c 4 4"]
    """The training cameras (every clip camera, clip order): camera-to-world, OpenCV RDF."""
    K: Float32[ndarray, "c 3 3"]
    sizes: tuple[tuple[int, int], ...]
    """(width, height) per camera."""
    capture_times: tuple[tuple[float, ...], ...] | None = None
    """``gt_times_per_frame`` as [frame][camera] seconds; None = frame / fps."""

    @classmethod
    def for_clip(
        cls,
        clip: MultiViewClip,
        train: TrainConfig,
        sh_degree: int,
        keyframe_step: int,
        holdout_positions: tuple[int, ...],
        render_depth: bool = False,
        capture_times: dict[int, list[float]] | None = None,
    ) -> "CheckpointMeta":
        """The meta of a model trained on ``clip``."""
        return cls(
            train=train,
            sh_degree=sh_degree,
            fps=float(clip.fps),
            num_frames=int(clip.frame_indices.shape[0]),
            keyframe_step=keyframe_step,
            holdout_positions=holdout_positions,
            render_depth=render_depth,
            world_T_cam=clip.world_T_cam.float().cpu().numpy(),
            K=clip.K.float().cpu().numpy(),
            sizes=tuple(clip.sizes),
            capture_times=tuple(tuple(capture_times[f]) for f in sorted(capture_times)) if capture_times is not None else None,
        )

    @classmethod
    def without_cameras(cls, train: TrainConfig, sh_degree: int, fps: float, num_frames: int, keyframe_step: int) -> "CheckpointMeta":
        """A model with no cameras: it deforms and exports, it cannot render (in memory only: ``save`` needs cameras)."""
        return cls(
            train=train,
            sh_degree=sh_degree,
            fps=fps,
            num_frames=num_frames,
            keyframe_step=keyframe_step,
            holdout_positions=(),
            render_depth=False,
            world_T_cam=np.zeros((0, 4, 4), np.float32),
            K=np.zeros((0, 3, 3), np.float32),
            sizes=(),
        )

    def trigs_config(self) -> TrigsTrainingConfig:
        """The TRiGS config the model was trained with."""
        config: TrigsTrainingConfig = self.train.to_trigs(self.fps, self.keyframe_step, self.holdout_positions)
        return dataclasses.replace(config, render_depth=True) if self.render_depth else config


@dataclass
class ScalarLog:
    """Duck-typed SummaryWriter: keeps every ``add_scalar``."""

    rows: dict[str, list[tuple[int, float]]] = field(default_factory=dict)

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self.rows.setdefault(tag, []).append((int(step), float(value)))

    def __getattr__(self, name: str) -> Callable[..., None]:
        # add_histogram, flush, ...: ignored.
        return lambda *_args, **_kwargs: None


@dataclass(frozen=True)
class TrainedClip:
    """A trained 4D Gaussian model and what is needed to render it.

    Build it with ``from_params`` or ``load``; it is the one caller of the trainer's private renderer, deformation and
    loss (``_render``, ``_deform``, ``_photometric_losses``, ``_eval_render_time``).
    """

    params: nn.ParameterDict
    trainer: TrigsTrainer
    meta: CheckpointMeta
    trigs_config: TrigsTrainingConfig
    """``meta.trigs_config()``, or a variant of it (``dataclasses.replace``: another temporal cut)."""
    cameras: CameraConfig
    """Every clip camera, in clip order."""
    capture_times: dict[int, list[float]] | None
    """``gt_times_per_frame`` the trainer was given (seconds per frame and clip camera); None = frame / fps."""
    scalars: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    train_seconds: float = 0.0
    peak_gpu_bytes: int = 0

    @classmethod
    def from_params(
        cls,
        params: nn.ParameterDict | Mapping[str, Tensor],
        meta: CheckpointMeta,
        device: torch.device,
        trainer: TrigsTrainer | None = None,
        scalars: dict[str, list[tuple[int, float]]] | None = None,
    ) -> "TrainedClip":
        """The model of ``params`` as ``meta`` describes it. An ``nn.ParameterDict`` is kept as it is (the trainer updates
        it in place); other tensors are copied to ``device`` as frozen parameters.

        ``trainer``: the trainer that trains ``params`` (``train_clip``); default a plain ``TrigsTrainer`` for rendering.
        """
        trainer = trainer if trainer is not None else TrigsTrainer(device=str(device))
        trainer._sequence_t_max = (meta.num_frames - 1) / meta.fps
        times: dict[int, list[float]] | None = (
            {f: list(row) for f, row in enumerate(meta.capture_times)} if meta.capture_times is not None else None
        )
        return cls(
            params=params if isinstance(params, nn.ParameterDict) else frozen_parameters(params, device),
            trainer=trainer,
            meta=meta,
            trigs_config=meta.trigs_config(),
            cameras=camera_config(
                torch.from_numpy(meta.world_T_cam), torch.from_numpy(meta.K), meta.sizes, device, meta.train.rs_signs(len(meta.sizes))
            ),
            capture_times=times,
            scalars=scalars if scalars is not None else {},
        )

    @classmethod
    def load(
        cls, path: Path, device: torch.device, clip: MultiViewClip | None = None, holdout_positions: tuple[int, ...] = ()
    ) -> "TrainedClip":
        """The model a ``save`` checkpoint holds, on ``device``.

        A checkpoint written before ``meta`` existed is read with the defaults it was trained with (``TrainConfig()``,
        keyframe step ``LEGACY_KEYFRAME_STEP``, capture time = frame / fps); its cameras come from ``clip`` (and
        ``holdout_positions``), or there are none (the model deforms and exports but cannot render).
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "meta" in checkpoint:
            meta: CheckpointMeta = from_json(CheckpointMeta, checkpoint["meta"])
        elif clip is not None:
            meta = CheckpointMeta.for_clip(clip, TrainConfig(), int(checkpoint["sh_degree"]), LEGACY_KEYFRAME_STEP, holdout_positions)
        else:
            meta = CheckpointMeta.without_cameras(
                TrainConfig(), int(checkpoint["sh_degree"]), float(checkpoint["fps"]), int(checkpoint["num_frames"]), LEGACY_KEYFRAME_STEP
            )
        return cls.from_params(checkpoint["params"], meta, device)

    def with_params(self, params: Mapping[str, Tensor]) -> "TrainedClip":
        """The same model settings with other parameters (e.g. the ASOG-decoded ones), on this model's device."""
        return dataclasses.replace(self, params=frozen_parameters(params, self.params["means"].device))

    @property
    def sh_degree(self) -> int:
        return self.meta.sh_degree

    @property
    def fps(self) -> float:
        return self.meta.fps

    @property
    def num_frames(self) -> int:
        return self.meta.num_frames

    def capture_time(self, cam: int, frame: int) -> float:
        """Base capture time of clip camera ``cam`` at clip frame ``frame``: the dataset's time, else frame / fps (no offset)."""
        return self.capture_times[frame][cam] if self.capture_times is not None else frame / self.fps

    def render_time(self, cameras: CameraConfig, cam: int, frame: int) -> float:
        """Time the trainer renders ``cam`` at: for the clip cameras the capture time plus the learned (gauge) offset, as
        TRiGS' eval does (``_eval_render_time``); other cameras (orbit) render at frame / fps."""
        if cameras is not self.cameras:
            return frame / self.fps
        return float(self.trainer._eval_render_time(self.params, frame, cam, self.capture_times, self.trigs_config))

    def rasterize(
        self, cameras: CameraConfig, cam: int, t: float | Tensor, config: TrigsTrainingConfig | None = None, near_m: float = GSPLAT_NEAR_M
    ) -> tuple[Tensor, Tensor, Tensor, dict]:
        """The trainer's raw render of camera ``cam`` at time ``t`` (seconds; a tensor carries its gradient): colours,
        alphas, gamma, info. ``config`` defaults to ``trigs_config``; Gaussians whose centre is nearer than ``near_m`` are not drawn."""
        config = config or self.trigs_config
        inputs: dict = self.trainer._render_inputs(self.params, cameras, cam, t, self.sh_degree, config)
        inputs["raster_kwargs"] = {"near_plane": near_m}
        return self.trainer._rasterize_inputs(self.params, inputs, cameras, cam, config)

    def deform(self, t: float) -> tuple[Float32[Tensor, "n 3"], Float32[Tensor, "n 4"], Tensor]:
        """Centres, wxyz quaternions and temporal opacity gamma of every row at time ``t`` (seconds)."""
        return self.trainer._deform(self.params, t, self.trigs_config)

    def photometric_losses(
        self,
        affine: Mapping[str, Tensor],
        colors: Tensor,
        alphas: Tensor,
        gt: Tensor,
        masks: Mapping[int, list[Tensor]],
        frame: int,
        cam: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The trainer's per-camera loss terms (rgb, alpha outside the mask, alpha-to-mask) of one render."""
        return self.trainer._photometric_losses(affine, colors, alphas, gt, masks, frame, cam, self.trigs_config)  # pyrefly: ignore[bad-argument-type]

    def render(
        self,
        cameras: CameraConfig,
        cam: int,
        frame: int,
        appearance: bool = False,
        compensation: CameraCompensation | None = None,
        near_m: float = GSPLAT_NEAR_M,
    ) -> tuple[Float32[Tensor, "h w 3"], Float32[Tensor, "h w 1"]]:
        """RGB (premultiplied over black, clamped to [0, 1]) and alpha of camera ``cam`` of ``cameras`` at clip frame ``frame``.

        Raw by default (no appearance affine, as TRiGS evaluates). ``appearance``: apply the camera's learned affine (the
        identity for held-out cameras). ``compensation``: render at capture time + ``offset_s`` with that affine instead
        of the learned values (the held-out test-time fit). ``near_m``: see ``rasterize``.
        """
        t: float = self.capture_time(cam, frame) + compensation.offset_s if compensation is not None else self.render_time(cameras, cam, frame)
        with torch.no_grad():
            rgb, alpha, _, _ = self.rasterize(cameras, cam, t, near_m=near_m)
        out: Tensor = rgb[0]
        if compensation is not None:
            out = out * out.new_tensor(compensation.gain) + out.new_tensor(compensation.bias)
        elif appearance and "cam_gain" in self.params and cameras is self.cameras:
            out = out * self.params["cam_gain"][cam] + self.params["cam_bias"][cam]
        return out.clamp(0.0, 1.0), alpha[0]

    def render_depth(self, cameras: CameraConfig, cam: int, frame: int) -> tuple[Float32[Tensor, "h w"], Float32[Tensor, "h w"]]:
        """Expected (alpha-normalised) camera z-depth (gsplat ``RGB+ED``, recipe patch 0003) and alpha at clip frame ``frame``."""
        config: TrigsTrainingConfig = dataclasses.replace(self.trigs_config, render_depth=True)
        with torch.no_grad():
            _, alpha, _, info = self.rasterize(cameras, cam, self.render_time(cameras, cam, frame), config)
        return info["render_depth"][0, ..., 0], alpha[0, ..., 0]

    def learned(self) -> list[CameraCompensation]:
        """Each clip camera's learned compensation (identity where a switch is off); ``offset_s`` is the effective offset."""
        n: int = len(self.cameras)
        offsets: list[float] = [0.0] * n
        if "camera_time_offsets" in self.params:
            offsets = [float(self.trainer._eval_render_time(self.params, 0, c, None, self.trigs_config)) for c in range(n)]
        gains: list[list[float]] = self.params["cam_gain"].detach().cpu().tolist() if "cam_gain" in self.params else [[1.0] * 3] * n
        biases: list[list[float]] = self.params["cam_bias"].detach().cpu().tolist() if "cam_bias" in self.params else [[0.0] * 3] * n
        return [CameraCompensation(gain=tuple(g), bias=tuple(b), offset_s=o) for g, b, o in zip(gains, biases, offsets, strict=True)]  # type: ignore[arg-type]

    def save(self, path: Path) -> None:
        """Checkpoint (.pt): the parameters on the CPU and ``meta`` as JSON (plus its fps, frames and SH degree as plain
        values, which checkpoints had before ``meta``)."""
        with atomic_write(path) as partial:
            torch.save(
                {
                    "params": {name: value.detach().cpu() for name, value in self.params.items()},
                    "meta": to_json(self.meta),
                    "sh_degree": self.sh_degree,
                    "fps": self.fps,
                    "num_frames": self.num_frames,
                },
                partial,
            )


def frozen_parameters(params: Mapping[str, Tensor], device: torch.device) -> nn.ParameterDict:
    """``params`` on ``device`` as parameters without gradients (a model that is rendered, not trained)."""
    return nn.ParameterDict({name: nn.Parameter(value.detach().to(device), requires_grad=False) for name, value in params.items()})


def camera_config(
    world_T_cam: Float32[Tensor, "c 4 4"],
    K: Float32[Tensor, "c 3 3"],
    sizes: Sequence[tuple[int, int]],
    device: torch.device,
    rs_signs: tuple[float, ...] | None = None,
) -> CameraConfig:
    """TRiGS cameras from camera-to-world poses (OpenCV RDF): viewmats are world -> camera; sizes as Python ints;
    ``rs_signs`` per camera (``TrainConfig.rs_signs``)."""
    viewmats: Float32[Tensor, "c 4 4"] = torch.linalg.inv(world_T_cam.double()).float().to(device)
    return HostSizedCameraConfig.from_matrices(
        viewmats=viewmats,
        Ks=K.float().to(device).contiguous(),
        widths=[w for w, _ in sizes],
        heights=[h for _, h in sizes],
        rs_signs=rs_signs,
    )


def capture_times_per_frame(times_s: Float64[ndarray, "cams frames"]) -> dict[int, list[float]]:
    """``gt_times_per_frame[f][c]`` from each camera's own frame times, relative to camera 0's first frame."""
    rel: Float64[ndarray, "cams frames"] = np.asarray(times_s, dtype=np.float64) - float(times_s[0, 0])
    return {f: [float(rel[c, f]) for c in range(rel.shape[0])] for f in range(rel.shape[1])}


def init_params(init: InitCloud, sh_degree: int, device: torch.device) -> tuple[nn.ParameterDict, int, float]:
    """TRiGS canonical parameters from the init cloud: (params, sh_degree, scene_extent)."""
    params, degree, scene_extent = build_canonical_from_npz(
        init.to_trigs_mapping(), fps=init.fps, keyframe_stride=init.keyframe_step, max_sh_degree=sh_degree, device=str(device)
    )
    if init.scales is not None:  # the builder keeps the rows' order and count
        params["scales"].data[:] = torch.from_numpy(init.scales).to(device).log()
    return params, degree, scene_extent


RESIDENT_FREE_FRACTION: float = 0.5
"""Training frames and masks go to the GPU when they need at most this share of the free GPU memory at train start."""


def trainer_frames(
    clip: MultiViewClip,
    masks: tuple[Float32[Tensor, "frames h w"], ...],
    holdout_names: tuple[str, ...],
    device: torch.device | None = None,
) -> tuple[dict[int, list[Tensor]], dict[int, list[Tensor]], tuple[int, ...]]:
    """What the trainer sees: ``gt_images[f][c]``, ``gt_alphas[f][c]`` in clip camera order, and the held-out positions.

    Held-out cameras get a black frame and an all-zero mask at every frame; their positions (indices into
    ``clip.camera_names``, the trainer's camera order) go to ``TrigsTrainingConfig.holdout_views``.

    ``device``: where the frames (uint8) and masks (float32, the values the trainer would copy) live. A CUDA device
    keeps them resident for the whole run (one copy per camera here, none per step); ``None`` keeps them where they
    are. Held-out data is never copied.
    """
    holdout_positions: tuple[int, ...] = tuple(clip.camera_names.index(name) for name in holdout_names)
    frames: dict[int, Tensor] = {}
    alphas: dict[int, Tensor] = {}
    for c in range(len(clip.camera_names)):
        if c in holdout_positions:
            frames[c] = torch.zeros_like(clip.frames[c][:1], device=device).expand_as(clip.frames[c])
            alphas[c] = torch.zeros_like(masks[c][:1], dtype=torch.float32, device=device).expand_as(masks[c])
        else:
            frames[c] = clip.frames[c] if device is None else clip.frames[c].to(device)
            alphas[c] = masks[c].to(device=device, dtype=torch.float32)
    num_frames: int = int(clip.frame_indices.shape[0])
    gt_images: dict[int, list[Tensor]] = {f: [frames[c][f] for c in range(len(clip.camera_names))] for f in range(num_frames)}
    gt_alphas: dict[int, list[Tensor]] = {f: [alphas[c][f] for c in range(len(clip.camera_names))] for f in range(num_frames)}
    return gt_images, gt_alphas, holdout_positions


def resident_device(
    clip: MultiViewClip, masks: tuple[Tensor, ...], holdout_names: tuple[str, ...], device: torch.device
) -> torch.device | None:
    """``device`` when the training cameras' frames plus float32 masks fit ``RESIDENT_FREE_FRACTION`` of its free memory."""
    if device.type != "cuda":
        return None
    train: list[int] = [c for c, name in enumerate(clip.camera_names) if name not in holdout_names]
    index: int = device.index if device.index is not None else torch.cuda.current_device()

    def resident(tensor: Tensor) -> bool:  # "cuda" and "cuda:0" are one device; Tensor.device always names the index
        return tensor.device.type == "cuda" and tensor.device.index == index

    need: int = sum(
        (0 if resident(clip.frames[c]) else clip.frames[c].nbytes) + (0 if resident(masks[c]) and masks[c].dtype == torch.float32 else masks[c].numel() * 4)
        for c in train
    )
    free, _ = torch.cuda.mem_get_info(device)
    if need <= RESIDENT_FREE_FRACTION * free:
        return device
    print(f"[open4dgs] frames + masks {need / 1e9:.2f} GB > {RESIDENT_FREE_FRACTION} x {free / 1e9:.2f} GB free: kept on the CPU")
    return None


StepCallback: TypeAlias = Callable[[int, "TrainedClip"], None]
"""``on_step(steps_done, live)``: after every optimizer step. ``live`` renders the model as trained so far (it holds the
trainer's own parameters, which TRiGS updates in place; ``train_seconds`` and ``peak_gpu_bytes`` are 0 until the end).
The trainer avoids host syncs, so a callback that renders or reads a tensor should do so only every few hundred steps.
An exception raised here ends the run and propagates out of ``train_clip`` (a Stop)."""


class _StepTicks:
    """TRiGS' ``progress_bar`` (a duck-typed tqdm: ``update`` after each step; ``set_postfix`` is optional) that calls ``on_step``."""

    def __init__(self, on_step: StepCallback, live: "TrainedClip") -> None:
        self.on_step: StepCallback = on_step
        self.live: TrainedClip = live
        self.steps: int = 0

    def update(self, n: int = 1) -> None:
        self.steps += n
        self.on_step(self.steps, self.live)


def require_fused_ssim() -> None:
    """Raise unless TRiGS's loss will use the fused SSIM kernel.

    Without the built Mojo kernels TRiGS falls back to torchmetrics SSIM: another number and ~10x slower. Callers that
    run expensive stages before training (the 4DAnyone views) check this first.
    """
    if trigs_losses._get_ssim_backend() != "fused":
        raise RuntimeError("hexels_mojo.fused_ssim does not import (Mojo kernels not built?): run `pixi run _hexels-mojo-build` in this env")


def train_clip(
    clip: MultiViewClip,
    masks: tuple[Float32[Tensor, "frames h w"], ...],
    init: InitCloud,
    config: TrainConfig,
    holdout_names: tuple[str, ...],
    device: torch.device | None = None,
    prior: MonoPriorLoss | None = None,
    capture_times: Float64[ndarray, "cams frames"] | None = None,
    on_step: StepCallback | None = None,
    camera_weights: tuple[float, ...] | None = None,
    camera_shares: tuple[float, ...] | None = None,
    start: Mapping[str, Tensor] | None = None,
    cropped: tuple[tuple[CroppedStack, ...], tuple[CroppedStack, ...]] | None = None,
) -> TrainedClip:
    """Train TRiGS on the clip's training cameras (every camera not in ``holdout_names``).

    ``cropped`` (optional): each camera's frames and mattes cropped to the person, read instead of ``clip.frames`` (which
    then only give the sizes) and ``masks`` (which may be empty); they stay on the device they are on. Without held-out cameras.

    ``prior`` (optional): the MoGe-2 prior loss holding maps of TRAINING cameras only; the trainer then renders
    ``RGB+ED`` and adds the loss per camera (recipe patch 0003); its ``prior/*`` scalars join ``scalars``.
    ``capture_times`` (optional): each clip camera's own frame times (seconds, clip order), given to the trainer as
    ``gt_times_per_frame`` instead of frame / fps.
    ``on_step`` (optional): progress, previews and Stop (``StepCallback``).
    ``camera_weights`` (optional): one factor per clip camera on its picture losses (colour and alpha, not ``prior``): how far
    its pictures are trusted. ``None``: 1 each.
    ``camera_shares`` (optional): one number per clip camera, how often a step draws it relative to the others (they need not
    sum to 1; a held-out camera is never drawn). ``None``: all alike.
    ``start`` (optional): the parameters of a model of the same ``init`` to go on from (``TrainConfig.schedule_start``); what a
    camera learned (``cam_gain``, ``cam_bias``) has one row per camera of this ``clip``.
    """
    dev: torch.device = device if device is not None else torch.device("cuda")
    require_fused_ssim()
    num_frames: int = int(clip.frame_indices.shape[0])
    if cropped is None and (len(masks) != len(clip.camera_names) or any(m.shape[0] != num_frames for m in masks)):
        raise ValueError("masks must be one (frames, h, w) tensor per clip camera")
    for name, values in (("camera_weights", camera_weights), ("camera_shares", camera_shares)):
        if values is not None and len(values) != len(clip.camera_names):
            raise ValueError(f"{name} has {len(values)} values for {len(clip.camera_names)} cameras")
    if cropped is not None and config.outside_mask == "ignore":
        raise ValueError("cropped frames are zero beside the mask, where the SSIM of outside_mask='ignore' still reads the picture")
    gt_images: Mapping[int, Sequence[Tensor | CroppedFrame]]
    gt_alphas: Mapping[int, Sequence[Tensor | CroppedFrame]]
    if cropped is None:
        gt_images, gt_alphas, holdout_positions = trainer_frames(
            clip, masks, holdout_names, resident_device(clip, masks, holdout_names, dev) if config.resident_frames else None
        )
    else:
        if holdout_names:
            raise ValueError("cropped frames have no held-out cameras")
        holdout_positions = ()
        gt_images, gt_alphas = ({f: [CroppedFrame(stack, f) for stack in stacks] for f in range(num_frames)} for stacks in cropped)
    if camera_shares is not None:
        camera_shares = tuple(0.0 if c in holdout_positions else share for c, share in enumerate(camera_shares))
    if prior is not None:
        leaked: set[int] = set(prior.positions) & set(holdout_positions)
        if leaked:
            raise ValueError(f"the prior holds maps of held-out cameras {sorted(clip.camera_names[c] for c in leaked)}")
    torch.manual_seed(config.seed)
    params, sh_degree, scene_extent = init_params(init, config.sh_degree, dev)
    for name, value in (start or {}).items():
        params[name] = nn.Parameter(value.detach().to(dev, copy=True), requires_grad=params[name].requires_grad if name in params else True)
    gt_times: dict[int, list[float]] | None = None
    if capture_times is not None:
        if capture_times.shape != (len(clip.camera_names), num_frames):
            raise ValueError(f"capture_times {capture_times.shape} must be (cameras, frames) = {(len(clip.camera_names), num_frames)}")
        gt_times = capture_times_per_frame(capture_times)
    meta: CheckpointMeta = CheckpointMeta.for_clip(clip, config, sh_degree, init.keyframe_step, holdout_positions, prior is not None, gt_times)
    writer: ScalarLog = ScalarLog()
    trainer: Open4dgsTrainer = Open4dgsTrainer(
        device=str(dev),
        pixel_stride=config.pixel_stride,
        adam_moments=config.adam_moments,
        fused_loss=config.fused_loss,
        fused_deform=config.fused_deform,
        fused_regularisers=config.fused_regularisers,
        camera_weights=camera_weights,
        camera_shares=camera_shares,
        lambda_lpips=config.lambda_lpips,
    )
    trainer.camera_loss_hook = prior
    # The model as it trains: TRiGS updates ``params`` in place; the returned clip replaces them with the result's.
    live: TrainedClip = TrainedClip.from_params(params, meta, dev, trainer=trainer, scalars=writer.rows)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize(dev)
    began: float = time.perf_counter()
    result = trainer.train_from_params(
        params=params,
        sh_degree=sh_degree,
        scene_extent=scene_extent,
        cameras=live.cameras,
        n_frames=num_frames,
        gt_images_per_frame=gt_images,
        gt_alphas_per_frame=gt_alphas,
        config=live.trigs_config,
        gt_times_per_frame=gt_times,
        writer=writer,
        progress_bar=_StepTicks(on_step, live) if on_step is not None else None,
    )
    torch.cuda.synchronize(dev)
    train_seconds: float = time.perf_counter() - began
    if prior is not None:
        prior.finish()
        writer.rows.update(prior.rows)
    return dataclasses.replace(live, params=result.params, train_seconds=train_seconds, peak_gpu_bytes=int(torch.cuda.max_memory_allocated(dev)))


def untrained_clip(
    clip: MultiViewClip, init: InitCloud, config: TrainConfig, holdout_names: tuple[str, ...], device: torch.device | None = None
) -> TrainedClip:
    """The init cloud as a renderable model (no training): the baseline the trained held-out numbers must beat."""
    dev: torch.device = device if device is not None else torch.device("cuda")
    holdout_positions: tuple[int, ...] = tuple(clip.camera_names.index(name) for name in holdout_names)
    params, sh_degree, _ = init_params(init, config.sh_degree, dev)
    return TrainedClip.from_params(params, CheckpointMeta.for_clip(clip, config, sh_degree, init.keyframe_step, holdout_positions), dev)
