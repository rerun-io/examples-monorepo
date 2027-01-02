"""The named camera layouts: the app's menu, and what each one brings to a run of ``fdanyone-run`` with the same cameras."""

from dataclasses import dataclass

from fdanyone_rerun.core import ViewLayout


@dataclass(frozen=True, slots=True)
class CameraLayout:
    """One named layout."""

    layout: ViewLayout
    """The run's camera rig."""
    steps: int | None = None
    """Training steps of the 4D person, over a schedule of that length; None: not measured, so the app and the CLI keep their own."""
    time: str = ""
    """What is known of a run's time (the example clip, RTX 5090)."""

    @property
    def hint(self) -> str:
        """What the app says under the dropdown when this layout is picked."""
        return "The viewer shows where the new cameras stand." + (f" Time: {self.time}." if self.time else "")


CAMERA_LAYOUTS: dict[str, CameraLayout] = {
    "6 views, full circle": CameraLayout(ViewLayout(views_per_layer=6)),
    "24 views, full circle": CameraLayout(
        ViewLayout(views_per_layer=24),
        time="about 5 min with training, about 3.5 min views only, for the example clip on an RTX 5090",  # 287 s; without the person 207 s
    ),
    "48 views, full circle at three heights": CameraLayout(
        ViewLayout(views_per_layer=16, layer_pitches=(-10, 15, 35)),
        # Against 5,000 steps, on real cameras the model never saw (three public clips, one seed): LPIPS -9.1 %, face LPIPS -10.2 %,
        # PSNR -0.32 dB, flicker 0.0592 -> 0.0626 (the real film: 0.0586), about 100 s more.
        steps=20_000,
        time="about 10 min with training, about 7 min views only, for the example clip on an RTX 5090",  # 601 s; the views alone 405 s
    ),
    "24 views, front half at two heights": CameraLayout(
        ViewLayout(views_per_layer=12, layer_pitches=(0, 30), start_yaw=-90, yaw_span=180),
        time="about 5.5 min with training, about 4.5 min views only, for the example clip on an RTX 5090",  # 336 s; without the person 257 s
    ),
}
"""Upstream's four example layouts by name (https://github.com/robbyant-research/4DAnyone#inference); the first is the app's default."""
DEFAULT_LAYOUT: str = next(iter(CAMERA_LAYOUTS))
