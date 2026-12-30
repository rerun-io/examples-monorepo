"""The studio's jobs for several photos with any multi-view model, on a synthetic room with known metres."""

import io
from dataclasses import replace

import numpy as np
import pytest
from jaxtyping import Float64
from monopriors.models.multiview.multiview_model import MultiviewPred
from monopriors.models.multiview.multiview_predictor import KnownCameras
from numpy import ndarray
from PIL import Image
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters

from viewnext_rerun.lift_blob import Lift, PosedDepth, pack_lift, unpack_depths, unpack_lift, unpack_lifts
from viewnext_rerun.runtime.multiview import StudioMultiView, as_ppm, moge_over_model, read_photo

WIDTH, HEIGHT = 64, 48
FOCAL_PX: float = 50.0
UNITS_PER_METRE: float = 0.2
"""The model's arbitrary scale in these tests: 1 m is 0.2 of its units, so the scene scale to recover is 5."""


def photo(width: int = WIDTH, height: int = HEIGHT) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (90, 120, 150)).save(buffer, format="PNG")
    return buffer.getvalue()


def depth_m(photo_index: int) -> Float64[ndarray, "h w"]:
    """A slanted wall, a different distance for each photo."""
    return np.linspace(2.0, 4.0, WIDTH)[None, :].repeat(HEIGHT, axis=0) + photo_index


def pose_m(x_m: float) -> Float64[ndarray, "4 4"]:
    pose = np.eye(4)
    pose[0, 3] = x_m
    return pose


class FakeModel:
    """Returns the true scene in its own units and in a world frame that is not the first camera's."""

    def __init__(self, jitter_m: float = 0.0, turned_view: int | None = None, units_per_metre: float = UNITS_PER_METRE, alone: str | None = None, blind_view: int | None = None, centre_px: tuple[float, float] = (WIDTH / 2, HEIGHT / 2)) -> None:
        self.centre_px = centre_px
        """The principal point that the model finds."""
        self.blind_view = blind_view
        """The model finds no depth in this photo."""
        self.jitter_m = jitter_m
        """Every other camera is this far off upwards, the noise that hides a very small camera move."""
        self.turned_view = turned_view
        """This view comes back rotated by 90 degrees: the model did not recognise the place."""
        self.units_per_metre = units_per_metre
        self.alone = alone
        """Why the model could not do its full work on this set."""
        self.shapes: list[tuple[int, ...]] = []
        self.known: KnownCameras | None = None

    def __call__(self, photos: list[ndarray], known: KnownCameras | None) -> list[MultiviewPred]:
        self.shapes, self.known = [p.shape for p in photos], known
        world = np.array([[0.0, 0.0, 1.0, 3.0], [1.0, 0.0, 0.0, -2.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
        out: list[MultiviewPred] = []
        for i, _ in enumerate(photos):
            pose = pose_m(0.5 * i if not self.jitter_m else 0.0)
            pose[1, 3] = self.jitter_m * (i % 2)
            if i == self.turned_view:
                pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
            pose[:3, 3] *= self.units_per_metre
            valid = np.ones((HEIGHT, WIDTH), bool)
            valid[:, :4] = False
            depth = (depth_m(i) * self.units_per_metre).astype(np.float32)
            depth[:, :4] = 999.0
            valid &= i != self.blind_view
            cam_T_world = np.linalg.inv(world @ pose)
            camera = PinholeParameters(
                name=f"camera_{i}",
                intrinsics=Intrinsics(camera_conventions="RDF", fl_x=FOCAL_PX, fl_y=FOCAL_PX, cx=self.centre_px[0], cy=self.centre_px[1], width=WIDTH, height=HEIGHT),
                extrinsics=Extrinsics(cam_R_world=cam_T_world[:3, :3], cam_t_world=cam_T_world[:3, 3]),
            )
            out.append(MultiviewPred(f"camera_{i}", np.zeros((HEIGHT, WIDTH, 3), np.uint8), depth, None, camera, valid_mask=valid, loopmap_only=self.alone))
        return out


def studio(model: FakeModel, moge: "FakeMoge", *, metric: bool = False, takes_known_cameras: bool = False) -> StudioMultiView:
    return StudioMultiView(model, moge, name="fake", label="Fake Model", metric=metric, takes_known_cameras=takes_known_cameras)


class FakeMoge:
    """Metric depth, off by a constant factor per photo as MoGe-2 is."""

    def __init__(self, factors: list[float], sky_rows: int = 0) -> None:
        self.factors = factors
        self.sky_rows = sky_rows
        """So many rows at the top show no surface."""
        self.calls: list[tuple[float | None, int]] = []

    def lift(self, image_bytes: bytes, fov_x: float | None = None, max_side: int = 1024) -> bytes:
        i = len(self.calls)
        self.calls.append((fov_x, max_side))
        z = (depth_m(i) * self.factors[i]).astype(np.float32)
        v, u = np.mgrid[:HEIGHT, :WIDTH]
        points = np.stack([(u - WIDTH / 2) / FOCAL_PX * z, (v - HEIGHT / 2) / FOCAL_PX * z, z], axis=-1).reshape(-1, 3).astype(np.float32)
        index = np.arange(self.sky_rows * WIDTH, len(points), dtype=np.uint32)
        n = len(index)
        header = dict(width=WIDTH, height=HEIGHT, K=np.eye(3).tolist(), model="moge-2-vitl-normal", count=n, fov_x=fov_x)
        return pack_lift(Lift(header, index, points[index], np.zeros((n, 3), np.uint8)))


def test_cameras_come_out_in_metres_in_the_first_photos_frame() -> None:
    lifts = unpack_lifts(studio(FakeModel(), FakeMoge([1.0, 1.0, 1.0])).reconstruct([photo()] * 3))
    for i, lift in enumerate(lifts):
        np.testing.assert_allclose(lift.header["c2w"], pose_m(0.5 * i), atol=1e-6)


def test_one_photo_with_a_wrong_moge_scale_does_not_change_the_scene_scale() -> None:
    lifts = unpack_lifts(studio(FakeModel(), FakeMoge([1.0, 1.6, 1.0])).reconstruct([photo()] * 3))
    np.testing.assert_allclose(lifts[2].header["c2w"], pose_m(1.0), atol=1e-6)


def surface_m(photo_index: int) -> Float64[ndarray, "n 3"]:
    """The true points of a photo's pixels that the model vouches for, in its camera and in metres."""
    z = depth_m(photo_index)
    v, u = np.mgrid[:HEIGHT, :WIDTH] + 0.5
    return np.stack([(u - WIDTH / 2) / FOCAL_PX * z, (v - HEIGHT / 2) / FOCAL_PX * z, z], axis=-1)[:, 4:].reshape(-1, 3)


@pytest.mark.parametrize("metric", [False, True])
def test_the_points_are_the_models_own_so_a_wrong_moge_does_not_move_them(metric: bool) -> None:
    """A photo's own guess is off by its own amount, so the same object stood in as many places as there were photos."""
    lifts = unpack_lifts(studio(FakeModel(units_per_metre=1.0 if metric else UNITS_PER_METRE), FakeMoge([1.0, 1.6, 1.0]), metric=metric).reconstruct([photo()] * 3))
    for i, lift in enumerate(lifts):
        np.testing.assert_allclose(lift.points, surface_m(i), rtol=1e-5, atol=1e-5)
        assert lift.header["scale"] == 1.0


def test_only_pixels_that_the_model_vouches_for_give_a_point() -> None:
    (first, _) = unpack_lifts(studio(FakeModel(), FakeMoge([1.0, 1.0])).reconstruct([photo()] * 2))
    assert first.header["count"] == len(first.points) == len(first.colors) == HEIGHT * (WIDTH - 4)
    assert (first.index % WIDTH >= 4).all()


def test_the_sky_that_moge_finds_gives_no_points() -> None:
    (first, second) = unpack_lifts(studio(FakeModel(), FakeMoge([1.0, 1.0], sky_rows=10)).reconstruct([photo()] * 2))
    for lift in (first, second):
        assert lift.header["count"] == len(lift.points) == (HEIGHT - 10) * (WIDTH - 4)
        assert (lift.index // WIDTH >= 10).all()


@pytest.mark.parametrize("centre_px", [(WIDTH / 2, HEIGHT / 2), (WIDTH / 2 + 6, HEIGHT / 2 - 3)], ids=["centred", "off centre"])
def test_the_camera_that_a_render_gets_puts_every_point_on_its_own_pixel(centre_px: tuple[float, float]) -> None:
    (first, _) = unpack_lifts(studio(FakeModel(centre_px=centre_px), FakeMoge([1.0, 1.0])).reconstruct([photo()] * 2))
    seen = first.points @ np.asarray(first.header["K"]).T
    rows, columns = np.divmod(first.index.astype(np.int64), WIDTH)
    np.testing.assert_allclose(seen[:, :2] / seen[:, 2:], np.stack([columns, rows], axis=1) + 0.5, atol=1e-3)
    assert (first.header["width"], first.header["height"]) == (WIDTH, HEIGHT)


def test_a_photo_without_any_depth_is_refused_by_number() -> None:
    with pytest.raises(ValueError, match="no depth in photo 2"):
        studio(FakeModel(blind_view=1), FakeMoge([1.0, 1.0])).reconstruct([photo()] * 2)


def test_the_header_names_the_model_and_its_scene_scale() -> None:
    (first, _) = unpack_lifts(studio(FakeModel(), FakeMoge([1.0, 1.0])).reconstruct([photo()] * 2))
    assert first.header["fake"]["scene_scale"] == pytest.approx(5.0, rel=1e-5) and "note" not in first.header["fake"]
    assert first.header["model"] == "fake"


def test_what_the_model_could_not_do_is_in_every_header() -> None:
    views = studio(FakeModel(alone="the photos have different shapes"), FakeMoge([1.0, 1.0, 1.0]))
    headers = [lift.header for lift in unpack_lifts(views.reconstruct([photo()] * 2))]
    headers += [view.header for view in unpack_depths(views.reconstruct_posed([photo()] * 2, cameras([0.0, 0.5])))]
    assert len(headers) == 4 and all("the photos have different shapes" in header["fake"]["note"] for header in headers)


def test_a_metric_model_keeps_its_size_whatever_moge_says() -> None:
    lifts = unpack_lifts(studio(FakeModel(units_per_metre=1.0), FakeMoge([1.3, 1.6]), metric=True).reconstruct([photo()] * 2))
    np.testing.assert_allclose(lifts[1].header["c2w"], pose_m(0.5), atol=1e-6)
    assert lifts[0].header["fake"]["scene_scale"] == 1.0


def test_a_metric_model_needs_no_shared_surface() -> None:
    lifts = unpack_lifts(studio(FakeModel(units_per_metre=1.0), FakeMoge([-1.0, -1.0]), metric=True).reconstruct([photo()] * 2))
    np.testing.assert_allclose(lifts[1].points, surface_m(1), rtol=1e-5, atol=1e-5)


def test_moge_gets_the_models_field_of_view_and_the_requested_size() -> None:
    moge = FakeMoge([1.0, 1.0])
    studio(FakeModel(), moge).reconstruct([photo()] * 2, max_side=512)
    fov_x = float(np.degrees(2 * np.arctan(WIDTH / 2 / FOCAL_PX)))
    assert moge.calls == [(pytest.approx(fov_x), 512)] * 2


def test_large_photos_reach_the_model_at_the_size_moge_lifts_them() -> None:
    model = FakeModel()
    studio(model, FakeMoge([1.0, 1.0])).reconstruct([photo(640, 480)] * 2, max_side=256)
    assert model.shapes == [(192, 256, 3)] * 2


@pytest.mark.parametrize(("size", "max_side"), [((641, 479), 256), ((479, 641), 300), ((1999, 1333), 1024), ((64, 48), 1024), ((300, 200), 100)])
def test_moge_gets_the_same_pixels_as_from_the_original_file(size: tuple[int, int], max_side: int) -> None:
    """`as_ppm(read_photo(...))` goes through the Space's `Lifter.lift` as the original photo does: decode, then shrink."""

    def space_pixels(blob: bytes) -> ndarray:
        image = Image.open(io.BytesIO(blob)).convert("RGB")
        scale = min(1.0, min(max(max_side, 256), 2048) / max(image.size))
        return np.asarray(image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC) if scale < 1 else image)

    noise = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(noise).save(buffer, format="JPEG")
    np.testing.assert_array_equal(space_pixels(as_ppm(read_photo(buffer.getvalue(), max_side))), space_pixels(buffer.getvalue()))


def test_a_lift_on_another_pixel_grid_than_the_models_is_an_error() -> None:
    """The Space's lifter and `read_photo` must shrink a photo alike, or the scale comes from the wrong pixels."""
    lift: Lift = unpack_lift(FakeMoge([1.0]).lift(b""))
    prediction: MultiviewPred = FakeModel()([np.zeros((HEIGHT, WIDTH, 3), np.uint8)], None)[0]
    with pytest.raises(RuntimeError, match="pixel grid"):
        moge_over_model(replace(lift, header={**lift.header, "height": HEIGHT // 2, "width": WIDTH * 2}), prediction)


def test_an_unreadable_photo_is_refused() -> None:
    with pytest.raises(ValueError, match="not a readable image"):
        studio(FakeModel(), FakeMoge([])).reconstruct([photo(), b"no image"])


def test_a_photo_without_a_shared_surface_gets_no_vote_on_the_scene_scale() -> None:
    lifts = unpack_lifts(studio(FakeModel(), FakeMoge([1.0, -1.0])).reconstruct([photo()] * 2))
    assert lifts[1].header["fake"]["scene_scale"] == pytest.approx(5.0, rel=1e-5)


def test_photos_that_share_no_surface_at_all_are_refused() -> None:
    with pytest.raises(ValueError, match="no size in metres"):
        studio(FakeModel(), FakeMoge([-1.0, -1.0])).reconstruct([photo()] * 2)


def cameras(x_m: list[float]) -> list[dict[str, object]]:
    fov_x = float(np.degrees(2 * np.arctan(WIDTH / 2 / FOCAL_PX)))
    return [{"c2w": pose_m(x).tolist(), "fov_x": fov_x} for x in x_m]


def posed(photos: int, x_m: list[float], moge: FakeMoge, model: FakeModel | None = None) -> list[PosedDepth]:
    return unpack_depths(studio(model or FakeModel(), moge).reconstruct_posed([photo()] * photos, cameras(x_m)))


def test_known_cameras_set_the_scale_of_the_depths() -> None:
    """The scene is in the units of the given cameras, whatever MoGe-2 would say."""
    views = posed(3, [0.0, 0.5, 1.0], FakeMoge([3.0, 3.0, 3.0]))
    for i, view in enumerate(views):
        np.testing.assert_allclose(view.depth[:, 4:], depth_m(i)[:, 4:], rtol=1e-5)
        assert view.header["fake"]["scale_from"] == "cameras"


def test_a_depth_map_covers_the_whole_view_and_is_empty_on_edges() -> None:
    (first, *_) = posed(3, [0.0, 0.5, 1.0], FakeMoge([1.0]))
    assert (first.header["width"], first.header["height"], first.header["crop"]) == (WIDTH, HEIGHT, [0.0, 0.0, 1.0, 1.0])
    assert (first.depth[:, :4] == 0).all()


@pytest.mark.parametrize("x_m", [[0.0], [0.0, 0.0, 0.0], [0.0, 0.002, -0.001]])
def test_cameras_that_do_not_move_take_the_scale_of_the_first_view_from_moge(x_m: list[float]) -> None:
    """The studio's units are MoGe-2's metres of the first photo, so its error factor (1.25) belongs in the depths."""
    views = posed(len(x_m), x_m, FakeMoge([1.25]), FakeModel(jitter_m=0.01))
    np.testing.assert_allclose(views[0].depth[:, 4:], 1.25 * depth_m(0)[:, 4:], rtol=1e-5)
    assert views[0].header["fake"]["scale_from"] == "moge"


def test_views_that_the_model_places_elsewhere_are_refused_by_number() -> None:
    with pytest.raises(ValueError, match="view 2"):
        posed(3, [0.0, 0.5, 1.0], FakeMoge([1.0]), FakeModel(turned_view=1))


@pytest.mark.parametrize("x_m", [[0.0, 1.0, 0.5], [0.0, -0.5, -1.0], [0.0, 0.0, 0.0]], ids=["swapped", "mirrored", "given ones stand still"])
def test_views_at_the_wrong_place_are_refused_also_when_they_look_the_right_way(x_m: list[float]) -> None:
    """The model has the cameras at 0, 0.5 and 1 m; the scale of MoGe-2 would hide that they do not match."""
    with pytest.raises(ValueError, match="does not find view . at its camera .* away"):
        posed(3, x_m, FakeMoge([1.0]))


def test_a_model_that_takes_known_cameras_gets_them_and_its_depth_is_used_as_it_is() -> None:
    model = FakeModel(units_per_metre=1.0, turned_view=1)  # its own cameras do not matter then
    views = unpack_depths(studio(model, FakeMoge([]), metric=True, takes_known_cameras=True).reconstruct_posed([photo()] * 2, cameras([0.0, 0.5])))
    assert model.known is not None
    np.testing.assert_allclose(model.known.world_T_cam, [pose_m(0.0), pose_m(0.5)])
    np.testing.assert_allclose(model.known.intrinsics[1], [[FOCAL_PX, 0, WIDTH / 2], [0, FOCAL_PX, HEIGHT / 2], [0, 0, 1]], rtol=1e-6)
    for i, view in enumerate(views):
        np.testing.assert_allclose(view.depth[:, 4:], depth_m(i)[:, 4:], rtol=1e-5)
        assert (view.depth[:, :4] == 0).all() and view.header["fake"]["scale_from"] == "model"


def test_wrong_cameras_are_refused() -> None:
    with pytest.raises(ValueError, match="2 images but 1 cameras"):
        studio(FakeModel(), FakeMoge([])).reconstruct_posed([photo()] * 2, cameras([0.0]))
    with pytest.raises(ValueError, match="4x4 c2w"):
        studio(FakeModel(), FakeMoge([])).reconstruct_posed([photo()], [{"c2w": [[1.0]], "fov_x": 50.0}])
    with pytest.raises(ValueError, match="4x4 c2w"):
        studio(FakeModel(), FakeMoge([])).reconstruct_posed([photo()], [{"c2w": {"m": 1.0}, "fov_x": 50.0}])
