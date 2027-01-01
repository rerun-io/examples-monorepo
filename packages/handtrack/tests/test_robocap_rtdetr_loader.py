"""RoboCap frame selection and the worker-to-trainer contract."""

from pathlib import Path

import pytest
import torch

pytest.importorskip("rerun.experimental.dataloader", reason="requires the Rerun dataloader")


def test_manifest_requires_explicit_disjoint_episodes_and_shards(tmp_path: Path) -> None:
    from handtrack.data.robocap_rtdetr_loader import read_manifest

    path = tmp_path / "manifest.json"
    path.write_text('{"train_segments":["a"],"held_out_segments":["b"]}')
    assert read_manifest(path).train_segments == ["a"]
    for invalid in ('{"train_segments":[],"held_out_segments":["b"]}',
                    '{"train_segments":["b"],"held_out_segments":["b"]}',
                    '{"train_segments":["a","a"],"held_out_segments":["b"]}',
                    '{"train_segments":["a"],"held_out_segments":["b"],"train_shards":["x"],"held_out_shards":["x"]}'):
        path.write_text(invalid)
        with pytest.raises(ValueError, match="manifest.json"):
            read_manifest(path)


def test_held_out_selection_is_disjoint_and_independent_of_catalog_order() -> None:
    from handtrack.data.robocap_rtdetr_loader import eval_frames

    bounds = {"a": (0, 99), "b": (3, 90), "short": (0, 1)}
    validation = eval_frames(bounds, {}, runs=1, run_length=2, seed=0)
    final = eval_frames(bounds, validation, runs=2, run_length=2, seed=1)
    assert final == eval_frames(dict(reversed(bounds.items())), validation, 2, 2, 1)
    assert set(final) == {"a", "b"}
    for segment, (a, b, c, d) in final.items():
        assert b == a + 1 and d == c + 1 and b < 50 <= c
        assert set(validation[segment]).isdisjoint(final[segment])


def test_camera_order_resize_and_missing_hand_trust() -> None:
    from handtrack.data.robocap_rtdetr_loader import frame_images

    sample = {"left": torch.tensor([1.0]), "right": torch.tensor([1.0])}
    for camera in range(4):
        sample[f"video{camera}"] = torch.full((3, 80, 100), camera * 30, dtype=torch.uint8)
        uv = torch.full((133, 2), torch.nan)
        uv[93:98] = torch.arange(5)[:, None] + camera * 10
        sample[f"uv{camera}"] = uv.flatten()
    batch = frame_images(sample)
    assert batch is not None
    assert batch.images.shape == (4, 3, 640, 640) and batch.images.dtype == torch.uint8
    assert batch.images[:, 0, 320, 320].tolist() == [0, 30, 60, 90]
    assert batch.visible.tolist() == [[5, 0]] * 4
    assert batch.targets[2, 0, 0].item() == pytest.approx(0.22)
    sample["right"].zero_()
    assert frame_images(sample) is None


def test_eval_model_names_must_be_safe_and_unique(tmp_path: Path) -> None:
    from handtrack.apis.eval_robocap_rtdetr import Config

    for names in (("stock", "stock"), ("stock", "../escape"), ("stock",)):
        with pytest.raises(ValueError):
            Config(catalog_url="test", manifest=tmp_path / "ids", out_dir=tmp_path, names=names, models=(Path("stock"), tmp_path))
