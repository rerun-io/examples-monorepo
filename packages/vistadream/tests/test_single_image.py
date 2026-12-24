"""The single-image pipeline's pure parts: photos of any format, depth with sky, the splats handed to Rerun."""

from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray
from PIL import Image
from plyfile import PlyData

from vistadream.api.single_img_pipeline import candidate_colors, change_map, depth_edges, fill_backdrop, load_photo
from vistadream.ops.connect import join_depth
from vistadream.ops.flux import predicted_image_latents
from vistadream.ops.gs.basic import Camera, Frame, Gaussian_Scene, save_ply
from vistadream.resize_utils import Bordered, add_border, process_image


def test_a_photo_keeps_its_exif_orientation_and_drops_alpha(tmp_path: Path) -> None:
    path: Path = tmp_path / "phone.jpg"
    exif: Image.Exif = Image.Exif()
    exif[0x0112] = 6  # stored landscape, shown portrait
    Image.new("RGB", (40, 30)).save(path, exif=exif)
    assert load_photo(path).size == (30, 40)

    png: Path = tmp_path / "alpha.png"
    Image.new("RGBA", (8, 8)).save(png)
    assert load_photo(png).mode == "RGB"


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((512, 512), (512, 512)),
        ((300, 200), (288, 192)),  # a small photo is not scaled up, only rounded to multiples of 32
        ((1020, 768), (512, 384)),
        ((2000, 50), (512, 32)),  # a panorama keeps at least one 32 px block
    ],
)
def test_the_working_image_never_grows_past_the_photo_or_the_longest_side(size: tuple[int, int], expected: tuple[int, int]) -> None:
    assert process_image(Image.new("RGB", size), max_dimension=512).size == expected


def test_the_border_goes_around_an_uncut_photo() -> None:
    photo: UInt8[ndarray, "64 96 3"] = np.random.default_rng(0).integers(1, 255, (64, 96, 3), dtype=np.uint8)
    canvas: Bordered = add_border(photo, 0.1)
    assert canvas.rgb.shape == (96, 128, 3) and (canvas.top, canvas.left) == (6, 9)
    np.testing.assert_array_equal(canvas.rgb[6:70, 9:105], photo)
    assert not canvas.border[6:70, 9:105].any() and canvas.border.sum() == 96 * 128 - 64 * 96
    assert not canvas.rgb[canvas.border].any()


def test_a_hole_search_without_any_usable_view_still_colours_its_cameras() -> None:
    """The normal end of a run: every hole is filled. OpenCV's colour map kills the process on an empty array."""
    np.testing.assert_array_equal(candidate_colors(np.zeros(3), None), np.full((3, 3), 90, dtype=np.uint8))
    colors: UInt8[ndarray, "3 3"] = candidate_colors(np.array([0.0, 0.1, 0.25]), 2)
    assert colors[0].tolist() == [90, 90, 90] and colors[2].tolist() == [0, 255, 120]
    assert len(set(colors[1].tolist())) > 1  # on the colour scale


def test_sky_becomes_a_finite_backdrop_behind_the_scene() -> None:
    depth: Float32[ndarray, "2 3"] = np.array([[np.inf, np.nan, 5.0], [1.0, 2.0, 4.0]], dtype=np.float32)
    valid: Bool[ndarray, "2 3"] = np.array([[False, False, True], [True, True, True]])
    filled: Float32[ndarray, "2 3"] = fill_backdrop(depth, valid)
    assert np.isfinite(filled).all() and filled.dtype == np.float32
    assert (filled[0, :2] > 5.0).all()
    np.testing.assert_array_equal(filled[valid], depth[valid])


def test_a_painted_surface_that_the_fit_pushes_behind_the_camera_stays_in_front() -> None:
    """The shift that joins a far wall can make a close object's depth negative; it must not land behind the scene."""
    holes: Bool[ndarray, "40 60"] = np.zeros((40, 60), dtype=np.bool_)
    holes[:, 40:] = True
    predicted: Float32[ndarray, "40 60"] = np.repeat(np.linspace(4.0, 6.0, 60, dtype=np.float32)[None], 40, axis=0)
    predicted[:, 55:] = 0.5  # a close object in the hole
    rendered: Float32[ndarray, "40 60"] = 2.0 * predicted - 5.0  # what is known fits exactly: 3 to 7 units
    rendered[holes] = 0.0
    rendered[10, 10] = 0.0  # a pinhole outside the mask
    joined = join_depth(rendered=rendered, predicted=predicted, holes=holes)
    np.testing.assert_allclose(joined[:, 40:50], (2.0 * predicted - 5.0)[:, 40:50], atol=0.05)
    assert (joined[:, 56:] > 0).all() and (joined[:, 56:] < rendered[~holes & (rendered > 0)].min()).all()
    assert abs(float(joined[10, 10]) - float(2.0 * predicted[10, 10] - 5.0)) < 0.05


def test_a_photo_without_any_depth_is_refused() -> None:
    with pytest.raises(ValueError, match="depth"):
        fill_backdrop(np.full((2, 2), np.inf, dtype=np.float32), np.zeros((2, 2), dtype=np.bool_))


def test_edges_are_occlusions_not_receding_surfaces_at_any_scale() -> None:
    """A floor that recedes smoothly stays; a step between two objects goes; the depth's unknown scale changes neither."""
    floor: Float32[ndarray, "50 40"] = np.repeat(np.geomspace(1.0, 2.0, 50, dtype=np.float32)[:, None], 40, axis=1)
    step: Float32[ndarray, "50 40"] = np.ones((50, 40), dtype=np.float32)
    step[:, 20:] = 1.5
    for scale in (0.1, 1.0, 100.0):
        assert not depth_edges(floor * np.float32(scale)).any()
        edges: Bool[ndarray, "50 40"] = depth_edges(step * np.float32(scale))
        assert edges[:, 19:21].all() and not edges[:, :18].any() and not edges[:, 22:].any()


def flat_scene(color: float = 0.25) -> Gaussian_Scene:
    """A 4 x 4 px view of a wall 2 units away: one grey, opacity 0.8."""
    size: int = 4
    rgb: Float32[ndarray, "4 4 3"] = np.full((size, size, 3), color, dtype=np.float32)
    scene: Gaussian_Scene = Gaussian_Scene()
    scene.device = "cpu"
    everywhere: Bool[ndarray, "4 4"] = np.ones((size, size), dtype=np.bool_)
    intrinsic: Float32[ndarray, "3 3"] = np.array([[4.0, 0.0, 2.0], [0.0, 4.0, 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    scene.add_trainable_frame(
        Frame(
            camera=Camera(H=size, W=size, intrinsic=intrinsic, cam_T_world=np.eye(4)),
            rgb=rgb,
            dpt=np.full((size, size), 2.0, dtype=np.float32),
            inpaint=everywhere,
            inpaint_wo_edge=everywhere,
        )
    )
    return scene


def test_the_scene_hands_rerun_activated_xyzw_splats() -> None:
    scene: Gaussian_Scene = flat_scene()
    with torch.no_grad():
        scene.gaussian_frames[0].rotation[:] = torch.tensor([0.0, 2.0, 0.0, 0.0])  # wxyz, not unit length
    splats = scene.stored().preview(max_rows=16)
    assert splats.centers.shape == (16, 3)
    np.testing.assert_allclose(splats.centers[:, 2], 2.0)
    np.testing.assert_allclose(splats.scales, 2.0 / 4.0 / np.sqrt(2.0), rtol=1e-5)  # one pixel's footprint
    np.testing.assert_allclose(splats.quaternions_xyzw, np.tile([1.0, 0.0, 0.0, 0.0], (16, 1)))
    np.testing.assert_array_equal(splats.colors_rgba, np.tile([64, 64, 64, 204], (16, 1)))  # 0.25 and opacity 0.8
    thinned = scene.stored().preview(max_rows=4)
    assert len(thinned.centers) == 4
    np.testing.assert_allclose(thinned.scales, 2.0 * splats.scales[:4], rtol=1e-5)  # each covers the area of four


@pytest.mark.parametrize("color", [0.0, 1.0])
def test_a_black_or_white_pixel_becomes_a_splat_that_can_be_trained(color: float) -> None:
    scene: Gaussian_Scene = flat_scene(color)
    assert torch.isfinite(scene.gaussian_frames[0].rgb).all()  # an infinite parameter has no gradient
    np.testing.assert_array_equal(scene.stored().preview(max_rows=16).colors_rgba[:, :3], round(color * 255))


def test_a_preview_shows_where_the_sampler_is_heading() -> None:
    clean = torch.tensor([[[1.0, -2.0]]])
    noise = torch.tensor([[[0.5, 3.0]]])

    def at(sigma: float) -> torch.Tensor:
        return (1.0 - sigma) * clean + sigma * noise

    torch.testing.assert_close(predicted_image_latents(at(0.8), at(0.6), 0.8, 0.6), clean)


def test_the_change_map_is_dark_where_the_prediction_stands_still() -> None:
    before: UInt8[ndarray, "4 4 3"] = np.full((4, 4, 3), 100, dtype=np.uint8)
    after: UInt8[ndarray, "4 4 3"] = before.copy()
    after[0, 0] = 60  # darker counts like brighter
    picture, mean = change_map(before, after)
    assert mean == pytest.approx(40 / 16)
    assert int(picture[0, 0].astype(int).sum()) > 300 > 30 > int(picture[1:].astype(int).max())


def test_the_saved_ply_holds_standard_3dgs_parameters(tmp_path: Path) -> None:
    save_ply(flat_scene().stored(), tmp_path / "scene.ply")
    vertices = PlyData.read(tmp_path / "scene.ply")["vertex"]
    assert len(vertices.data) == 16
    np.testing.assert_allclose(vertices["z"], 2.0)
    np.testing.assert_allclose(vertices["f_dc_0"] * 0.28209479 + 0.5, 0.25, atol=1e-6)
    np.testing.assert_allclose(1.0 / (1.0 + np.exp(-vertices["opacity"])), 0.8, atol=1e-6)
    np.testing.assert_allclose(np.exp(vertices["scale_0"]), 0.5 / np.sqrt(2.0), rtol=1e-5)
    np.testing.assert_allclose(vertices["rot_0"], 1.0)  # wxyz, as in every 3DGS PLY
