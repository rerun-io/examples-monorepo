"""Resolve the reader-facing target-view layout and inference grouping."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fdanyone.config import CAMERA
from fdanyone.errors import ConfigurationError

VIEWS_PER_GROUP = 6
MIN_PITCH = -15
MAX_PITCH = 45

MAX_REFERENCE_VIDEOS = 4
"""The denoiser reads the source and exactly four references: real videos first, proposals in the slots left."""

# RCP proposals on the front-first 24-camera ring: yaw 60, 135, 210, 285, 0 and 180 degrees.
# Single-video runs use the first four; partial references are filled back first, then sides.
RCP_CAMERA_ORDER = (4, 9, 14, 19, 0, 12)
RCP_FILL_PRIORITY = (12, 19, 4)


@dataclass(frozen=True)
class TargetView:
    """One requested camera in the layer-major public view order."""

    camera_id: int
    layer_index: int
    pitch: int
    yaw: float


@dataclass(frozen=True)
class ViewPlan:
    """Validated target cameras and method components for one run."""

    views_per_layer: int
    layer_pitches: tuple[int, ...]
    start_yaw: int
    yaw_span: int
    enable_rcp: bool
    enable_tcr: bool
    external_reference_count: int = 0
    """Synchronized input videos beside the source (0-4)."""

    @property
    def target_packed_views(self) -> int:
        """Source tokens beside the targets: the source, and the four references packed into one view."""
        return 2 if self.enable_rcp or self.external_reference_count else 1

    @property
    def num_layers(self) -> int:
        return len(self.layer_pitches)

    @property
    def num_target_views(self) -> int:
        return self.views_per_layer * self.num_layers

    @property
    def num_groups(self) -> int:
        return self.num_target_views // VIEWS_PER_GROUP

    @property
    def target_views(self) -> tuple[TargetView, ...]:
        step = self.yaw_span / self.views_per_layer
        return tuple(
            TargetView(
                camera_id=layer_index * self.views_per_layer + view_index,
                layer_index=layer_index,
                pitch=pitch,
                yaw=self.start_yaw + view_index * step,
            )
            for layer_index, pitch in enumerate(self.layer_pitches)
            for view_index in range(self.views_per_layer)
        )

    @property
    def front_camera_ids(self) -> tuple[int, ...]:
        return tuple(view.camera_id for view in self.target_views if abs(view.yaw % 360.0) < 1e-8)

    @property
    def rcp_camera_ids(self) -> tuple[int, ...]:
        return RCP_CAMERA_ORDER if self.enable_rcp else ()

    @property
    def rcp_reference_indices(self) -> tuple[int, ...]:
        """Which proposals (indices into ``rcp_camera_ids``) fill the reference slots the input videos leave."""
        if not self.enable_rcp:
            return ()
        if not self.external_reference_count:
            return tuple(range(MAX_REFERENCE_VIDEOS))
        cameras = RCP_FILL_PRIORITY[: MAX_REFERENCE_VIDEOS - self.external_reference_count]
        return tuple(RCP_CAMERA_ORDER.index(camera) for camera in cameras)

    @property
    def proposal_target_ids(self) -> tuple[int, ...] | None:
        """The target cameras that serve as the proposal cameras, so one skeleton does for both; None: the proposals get
        cameras of their own. On the canonical ring they are the same cameras. On another full circle at the proposals' pitch
        they are the nearest ones, at most half a step away: 7.5 degrees with 16 cameras, 15 with 12, the fewest allowed."""
        if not self.enable_rcp:
            return None
        if self.is_canonical_target_ring:
            return RCP_CAMERA_ORDER
        full_circle = self.start_yaw == 0 and self.yaw_span == 360
        pitch = int(CAMERA.pitch_degrees)
        if self.external_reference_count or not full_circle or self.views_per_layer < 12 or pitch not in self.layer_pitches:
            return None
        first = self.layer_pitches.index(pitch) * self.views_per_layer
        return tuple(first + round(camera * self.views_per_layer / CAMERA.count) for camera in RCP_CAMERA_ORDER)

    @property
    def reused_proposals(self) -> tuple[int, ...]:
        """The target views that are the finished proposals, so the target pass denoises one group less. Empty beside
        reference videos: reuse was not measured there."""
        return () if self.external_reference_count else self.proposal_target_ids or ()

    @property
    def is_canonical_target_ring(self) -> bool:
        return (
            self.views_per_layer == CAMERA.count
            and self.layer_pitches == (int(CAMERA.pitch_degrees),)
            and self.start_yaw == 0
            and self.yaw_span == 360
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "views_per_layer": self.views_per_layer,
            "layer_pitches": list(self.layer_pitches),
            "start_yaw": self.start_yaw,
            "yaw_span": self.yaw_span,
            "enable_rcp": self.enable_rcp,
            "enable_tcr": self.enable_tcr,
            **({"external_reference_count": self.external_reference_count} if self.external_reference_count else {}),
        }

    @classmethod
    def from_dict(cls, value: object) -> ViewPlan:
        if not isinstance(value, dict):
            raise ConfigurationError("View plan must be a JSON object.")
        try:
            return resolve_view_plan(
                views_per_layer=value["views_per_layer"],
                layer_pitches=value["layer_pitches"],
                start_yaw=value["start_yaw"],
                yaw_span=value["yaw_span"],
                enable_rcp=value["enable_rcp"],
                enable_tcr=value["enable_tcr"],
                external_reference_count=value.get("external_reference_count", 0),
            )
        except KeyError as exc:
            raise ConfigurationError(f"View plan is missing {exc.args[0]!r}.") from None


def _integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer, got {value!r}.")
    return value


def _layer_pitches(value: object) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ConfigurationError("layer_pitches must be a non-empty list of integer degrees.")
    pitches = tuple(_integer("Each layer pitch", pitch) for pitch in value)
    if len(set(pitches)) != len(pitches):
        raise ConfigurationError(f"layer_pitches must not contain duplicates, got {list(pitches)}.")
    invalid = [pitch for pitch in pitches if not MIN_PITCH <= pitch <= MAX_PITCH]
    if invalid:
        raise ConfigurationError(
            f"Each layer pitch must be between {MIN_PITCH} and {MAX_PITCH} degrees, got {invalid}."
        )
    return pitches


def resolve_view_plan(
    *,
    views_per_layer: int = 24,
    layer_pitches: Sequence[int] = (15,),
    start_yaw: int = 0,
    yaw_span: int = 360,
    enable_rcp: bool = True,
    enable_tcr: bool = True,
    external_reference_count: int = 0,
) -> ViewPlan:
    """Validate the compact CLI settings before expensive work starts."""

    views_per_layer = _integer("views_per_layer", views_per_layer)
    if views_per_layer <= 0:
        raise ConfigurationError(f"views_per_layer must be positive, got {views_per_layer}.")
    pitches = _layer_pitches(layer_pitches)
    start_yaw = _integer("start_yaw", start_yaw)
    start_yaw = (start_yaw + 180) % 360 - 180
    yaw_span = _integer("yaw_span", yaw_span)
    if not 0 < yaw_span <= 360:
        raise ConfigurationError(f"yaw_span must be between 1 and 360 degrees, got {yaw_span}.")
    total_views = views_per_layer * len(pitches)
    if total_views % VIEWS_PER_GROUP:
        raise ConfigurationError(f"Total target views ({total_views}) must be divisible by {VIEWS_PER_GROUP}.")
    if not isinstance(enable_rcp, bool):
        raise ConfigurationError(f"enable_rcp must be True or False, got {enable_rcp!r}.")
    if not isinstance(enable_tcr, bool):
        raise ConfigurationError(f"enable_tcr must be True or False, got {enable_tcr!r}.")

    external_reference_count = _integer("external_reference_count", external_reference_count)
    if not 0 <= external_reference_count <= MAX_REFERENCE_VIDEOS:
        raise ConfigurationError(f"external_reference_count must be between 0 and {MAX_REFERENCE_VIDEOS}.")

    if external_reference_count:
        # The denoiser takes one source or five: proposals must fill the slots the input videos leave, at any view count.
        rcp_active = external_reference_count < MAX_REFERENCE_VIDEOS
    else:
        # One target group is generated directly, without proposal views.
        rcp_active = enable_rcp and total_views > VIEWS_PER_GROUP
    return ViewPlan(
        views_per_layer=views_per_layer,
        layer_pitches=pitches,
        start_yaw=start_yaw,
        yaw_span=yaw_span,
        enable_rcp=rcp_active,
        enable_tcr=enable_tcr,
        external_reference_count=external_reference_count,
    )
