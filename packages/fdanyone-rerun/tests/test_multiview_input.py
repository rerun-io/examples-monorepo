"""Synchronized input videos beside the source: which generated references fill the model's four places, and what is refused."""

from pathlib import Path

import pytest

from fdanyone.errors import ConfigurationError
from fdanyone.inputs import validate_input_files
from fdanyone.views import ViewPlan, resolve_view_plan
from fdanyone_rerun.core import RunConfig

RING_YAWS: dict[int, int] = {camera: camera * 15 for camera in range(24)}
"""The proposal cameras' yaws, degrees: the front-first 24-camera ring."""


def _filled_yaws(plan: ViewPlan) -> list[int]:
    return [RING_YAWS[plan.rcp_camera_ids[index]] for index in plan.rcp_reference_indices]


@pytest.mark.parametrize(
    ("references", "filled"),
    [(1, [180, 285, 60]), (2, [180, 285]), (3, [180]), (4, [])],
)
@pytest.mark.parametrize("views", [6, 24])
def test_generated_views_fill_the_places_the_input_videos_leave(references: int, filled: list[int], views: int) -> None:
    plan = resolve_view_plan(views_per_layer=views, external_reference_count=references)
    assert _filled_yaws(plan) == filled
    assert plan.enable_rcp == bool(filled)  # four references: no proposal pass
    assert plan.target_packed_views == 2
    assert ViewPlan.from_dict(plan.to_dict()) == plan


def test_one_input_video_plans_as_before() -> None:
    six, orbit = resolve_view_plan(views_per_layer=6), resolve_view_plan(views_per_layer=24)
    assert (six.enable_rcp, six.target_packed_views, six.rcp_reference_indices) == (False, 1, ())
    assert (orbit.enable_rcp, orbit.target_packed_views, _filled_yaws(orbit)) == (True, 2, [60, 135, 210, 285])
    assert "external_reference_count" not in orbit.to_dict()


@pytest.mark.parametrize(
    ("paths", "message"),
    [(tuple(Path(f"{index}.mp4") for index in range(5)), "at most 4"), ((Path("a.mp4"), Path("a.mp4")), "distinct")],
)
def test_bad_reference_lists_are_rejected_when_configured(paths: tuple[Path, ...], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        RunConfig(reference_video_paths=paths)


def test_references_must_exist_and_not_repeat_the_source(tmp_path: Path) -> None:
    source: Path = tmp_path / "source.mp4"
    source.touch()
    with pytest.raises(ConfigurationError, match="Do not include the source"):
        validate_input_files(source, (source,))
    with pytest.raises(ConfigurationError, match="does not exist"):
        validate_input_files(source, (tmp_path / "missing.mp4",))


def test_rcp_target_reuse_for_48_views_and_excluded_routes() -> None:
    from fdanyone.model.routing import routing_steps, validate_routes

    plan = resolve_view_plan(views_per_layer=16, layer_pitches=(-10, 15, 35))
    reused = plan.rcp_target_camera_ids
    assert reused is not None
    assert reused == (19, 22, 25, 29, 16, 24)
    routes = routing_steps(view_plan=plan, num_steps=4, tcr_stride=2, freeze_after_one_cycle=True, exclude=reused)
    assert len(routes) == 4 and all(len(step) == 7 for step in routes)
    validate_routes(routes, plan.num_target_views, exclude=reused)
    assert resolve_view_plan(views_per_layer=6, layer_pitches=(15,)).rcp_target_camera_ids is None
    assert resolve_view_plan(views_per_layer=16, layer_pitches=(-10, 15, 35), external_reference_count=1).rcp_target_camera_ids is None
