"""The GPU memory of cropping 48 views for the training, counted on the CPU: torch's fake tensors have a device and a size
but no memory."""

from contextlib import nullcontext

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_leaves

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (fdanyone-rerun envs)")

FRAMES, HEIGHT, WIDTH = 121, 1280, 704
GPU = torch.device("cuda:0")


class GpuMeter(TorchDispatchMode):
    """Inside a ``FakeTensorMode``: leaves it what touches the GPU, runs the rest for real, and counts the bytes of the live
    GPU storages after every operation."""

    def __init__(self) -> None:
        super().__init__()
        self._live: dict[int, tuple[StorageWeakRef, int]] = {}
        self.peak: int = 0

    def now(self) -> int:
        self._live = {key: entry for key, entry in self._live.items() if not entry[0].expired()}
        return sum(size for _, size in self._live.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # noqa: ANN001, ANN204
        kwargs = kwargs or {}
        on_gpu = any(isinstance(leaf, FakeTensor) or leaf == GPU for leaf in tree_leaves((args, kwargs)) if isinstance(leaf, torch.Tensor | torch.device))
        with nullcontext() if on_gpu else _disable_current_modes():
            out = func(*args, **kwargs)
        for leaf in tree_leaves(out):
            if isinstance(leaf, torch.Tensor) and leaf.device.type == "cuda":
                storage = leaf.untyped_storage()
                reference = StorageWeakRef(storage)
                self._live[reference.cdata] = (reference, storage.nbytes())
        self.peak = max(self.peak, self.now())
        return out


class FakeMoge:
    """MoGe-2's outputs for a batch, without its own memory."""

    def predict_geometry(self, batch: torch.Tensor, **_: float) -> object:
        from types import SimpleNamespace

        shape = batch.shape[:3]
        ones = torch.ones(shape, device=batch.device)
        return SimpleNamespace(mask_bhw=ones, depth_bhw=ones, normals_bhw3=torch.ones((*shape, 3), device=batch.device))


def _crop_peak(num_views: int, room: int, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """Peak GPU bytes while ``num_views`` full-size views are cropped, and the bytes the training keeps of them there."""
    from open4dgs.catalog_clip import MultiViewClip
    from open4dgs.cropped import CroppedStack, matte_tiles

    from fdanyone_rerun import person4d

    matte = torch.zeros((1, HEIGHT, WIDTH), dtype=torch.uint8)
    matte[:, 200:1100, 250:470] = 255  # a standing person, as large as in the example clip
    tiles = matte_tiles(matte.expand(FRAMES, -1, -1))
    monkeypatch.setattr(person4d, "_moge", lambda clip, report: FakeMoge())
    monkeypatch.setattr(person4d, "_view_room", lambda: room)
    monkeypatch.setattr(person4d, "free_gpu", lambda: (0.0, 0.0))
    clip = MultiViewClip(
        camera_names=tuple(f"{view:02d}" for view in range(num_views)),
        frames=tuple(torch.zeros(1, dtype=torch.uint8).expand(FRAMES, HEIGHT, WIDTH, 3) for _ in range(num_views)),
        valid=tuple(torch.ones((HEIGHT, WIDTH), dtype=torch.bool) for _ in range(num_views)),
        K=torch.eye(3).expand(num_views, 3, 3),
        world_T_cam=torch.eye(4).expand(num_views, 4, 4),
        fps=24.0,
        frame_indices=torch.arange(FRAMES),
        people=None,
        stored_sizes=((WIDTH, HEIGHT),) * num_views,
        lenses=(None,) * num_views,
    )
    with FakeTensorMode(allow_non_fake_inputs=True), GpuMeter() as meter:
        whole = [torch.zeros(1, dtype=torch.uint8).expand(FRAMES, HEIGHT, WIDTH, 3) for _ in range(num_views)]
        mattes = [CroppedStack(torch.empty((len(tiles.ids), 16, 16), dtype=torch.uint8, device=GPU), tiles, unit=True) for _ in range(num_views)]
        meter.peak = 0
        kept = person4d._crop_views(clip, whole, mattes, person4d.PersonConfig(), GPU, lambda _line: None, None, None)
        return meter.peak, meter.now() if kept else 0


@pytest.mark.parametrize(("num_views", "room"), [(48, 13_500_000_000), (12, 1_000_000_000)], ids=["48 views fit", "12 views do not"])
def test_cropping_holds_one_whole_view_on_the_gpu_at_a_time(num_views: int, room: int, monkeypatch: pytest.MonkeyPatch) -> None:
    whole_view: int = FRAMES * HEIGHT * WIDTH * 3
    peak, kept = _crop_peak(num_views, room, monkeypatch)
    assert kept < 1.5 * room, "what does not fit has left the GPU, its mattes too"
    # One view's frames (3 bytes a pixel), its maps (5) and the batches they are joined from (5 more).
    assert peak - kept < 5 * whole_view


@pytest.mark.parametrize(("num_views", "stride"), [(6, 1), (15, 1), (24, 3), (48, 6)])
def test_the_views_take_turns_with_the_prior(num_views: int, stride: int) -> None:
    from fdanyone_rerun.person4d import _prior_stride

    assert _prior_stride(num_views) == stride
    with_maps = [[view for view in range(num_views) if frame in range(view % stride, 121, stride)] for frame in range(121)]
    assert {len(views) for views in with_maps} == {num_views // stride}
    yaws = sorted(view * 360 / 24 for view in with_maps[0]) if num_views == 24 else [0, 45]
    assert yaws[1] - yaws[0] == 45, "24 views: one every 45 degrees"
