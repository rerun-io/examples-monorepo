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


@pytest.mark.parametrize(
    ("views_per_layer", "pitches", "views", "yaws"),
    [(24, (15,), (4, 9, 14, 19, 0, 12), [60, 135, 210, 285, 0, 180]), (16, (-10, 15, 35), (19, 22, 25, 29, 16, 24), [67.5, 135, 202.5, 292.5, 0, 180])],
)
def test_dense_circles_keep_the_proposals_as_views(views_per_layer: int, pitches: tuple[int, ...], views: tuple[int, ...], yaws: list[float]) -> None:
    from fdanyone.model.routing import routing_steps, validate_routes

    plan = resolve_view_plan(views_per_layer=views_per_layer, layer_pitches=pitches)
    assert plan.reused_proposals == views
    assert [(plan.target_views[view].yaw, plan.target_views[view].pitch) for view in views] == [(yaw, 15) for yaw in yaws]
    routes = routing_steps(view_plan=plan, num_steps=4, tcr_stride=2, freeze_after_one_cycle=True, exclude=views)
    assert [len(step) for step in routes] == [plan.num_groups - 1] * 4
    validate_routes(routes, plan.num_target_views, exclude=views)


@pytest.mark.parametrize("views_per_layer", range(12, 61, 6))
def test_every_dense_circle_has_six_views_near_the_proposals(views_per_layer: int) -> None:
    plan = resolve_view_plan(views_per_layer=views_per_layer, layer_pitches=(15,))
    assert len(set(plan.reused_proposals)) == 6
    gaps = [abs(plan.target_views[view].yaw - RING_YAWS[camera]) for view, camera in zip(plan.reused_proposals, plan.rcp_camera_ids, strict=True)]
    assert max(gaps) <= 180 / views_per_layer + 1e-9


def test_the_proposals_stay_apart_from_the_views() -> None:
    assert resolve_view_plan(views_per_layer=6).reused_proposals == (), "one group makes no proposals"
    assert resolve_view_plan(views_per_layer=12, layer_pitches=(0, 30), start_yaw=-90, yaw_span=180).proposal_target_ids is None, "a half circle"
    beside_videos = resolve_view_plan(views_per_layer=24, external_reference_count=2)
    assert beside_videos.reused_proposals == (), "reuse was not measured beside input videos"
    assert beside_videos.proposal_target_ids == (4, 9, 14, 19, 0, 12), "but the same cameras share their skeletons"
