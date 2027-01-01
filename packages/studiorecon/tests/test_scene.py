"""The scene: joined parameters move and render as their two parts do, and the layer plays at the clip's frames."""

from pathlib import Path

import numpy as np
import pytest
import torch
from synthetic_models import people_model, room_model
from synthetic_scene import synthetic_scene


def test_the_room_holds_still_through_the_window_and_the_people_move_as_before() -> None:
    from studiorecon.scene import join_models

    scene = synthetic_scene(frames=8)
    room, people = room_model(scene), people_model(scene)
    joined = join_models(room, people)
    n = len(room.params["means"])
    assert joined.num_frames == 8 and joined.fps == people.fps and joined.sh_degree == 3
    for frame in (0, 3, 7):
        t = frame / joined.fps
        means, quats, gamma = joined.deform(t)
        assert torch.equal(means[:n], room.params["means"])
        assert torch.all(gamma[:n] == 1.0)
        for ours, theirs in zip((means[n:], quats[n:], gamma[n:]), people.deform(t), strict=True):
            torch.testing.assert_close(ours, theirs)


def test_a_lower_sh_degree_is_padded_with_zeros() -> None:
    from studiorecon.scene import join_models

    scene = synthetic_scene(frames=4)
    room, people = room_model(scene, sh_degree=1), people_model(scene, sh_degree=3)
    room.params["shN"][:] = 0.1
    n = len(room.params["means"])
    shN = join_models(room, people).params["shN"]
    assert shN.shape[1:] == (15, 3)
    assert torch.all(shN[:n, :3] == 0.1) and torch.all(shN[:n, 3:] == 0.0)
    flat = join_models(room_model(scene, sh_degree=0), people_model(scene, sh_degree=0))
    assert flat.sh_degree == 0 and "shN" not in flat.params


def test_the_layer_plays_the_people_at_the_frames_of_the_window(tmp_path: Path) -> None:
    from gsplat_rust_renderer.asog_decode import decode, evaluate, parse_asog
    from rerun.chunk import RrdReader

    from studiorecon.clip import layer_file
    from studiorecon.contract import checkpoint_file, splats_entity
    from studiorecon.scene import build_scene

    scene = synthetic_scene(frames=8)
    room_model(scene).save(checkpoint_file(tmp_path, "room", "take"))
    people_model(scene).save(checkpoint_file(tmp_path, "people_w002", "take"))
    build_scene(tmp_path, "take", 2, (41, 49))

    reader = RrdReader(layer_file(tmp_path, "scene_w002", "take"))
    assert [store.recording_id for store in reader.recordings()] == ["take"]
    cells: dict[str, list] = {}
    for chunk in reader.stream().filter(content=splats_entity(2)).to_chunks():
        batch = chunk.to_record_batch()
        cells |= {name: batch.column(name)[0].as_py() for name in batch.schema.names if name.startswith("AnimatedSogSplats3D")}
    assert cells["AnimatedSogSplats3D:frame_origin"] == [41.0]
    asog = parse_asog(bytes(cells["AnimatedSogSplats3D:asog"]), "take")
    assert asog.manifest.timeline.frame_rate == scene.clip.fps and asog.manifest.timeline.total_frames == 8

    decoded = decode(asog)
    red = decoded.sh0[:, 0] - decoded.sh0[:, 2] > 1.5  # person 0; the walls are nearly grey
    walked = scene.joints.xyz[0].mean(axis=1)
    middle = []
    for frame in (0, 7):
        pose = evaluate(decoded, asog.manifest, frame / scene.clip.fps, 0.05)
        middle.append(np.average(pose.positions[red], axis=0, weights=pose.weights[red]))
    np.testing.assert_allclose(middle[1] - middle[0], walked[7] - walked[0], atol=0.01)


def test_the_room_and_the_people_lie_alone_beside_the_scene(tmp_path: Path) -> None:
    from gsplat_rust_renderer.asog_decode import parse_asog
    from rerun.chunk import RrdReader

    from studiorecon.clip import layer_file
    from studiorecon.contract import ROOM_SPLATS, checkpoint_file, people_splats_entity, splats_entity
    from studiorecon.scene import build_scene

    scene = synthetic_scene(frames=8)
    room, people = room_model(scene), people_model(scene)
    room.save(tmp_path / "elsewhere" / "room" / "take.pt")
    people.save(checkpoint_file(tmp_path, "people_w000", "take"))
    build_scene(tmp_path, "take", 0, (41, 49), tmp_path / "elsewhere" / "room" / "take.pt")

    def cells(entity: str) -> dict[str, list]:
        found: dict[str, list] = {}
        for chunk in RrdReader(layer_file(tmp_path, "scene_w000", "take")).stream().filter(content=entity).to_chunks():
            assert chunk.is_static
            batch = chunk.to_record_batch()
            found |= {name: batch.column(name)[0].as_py() for name in batch.schema.names}
        return found

    still = cells(ROOM_SPLATS)
    centres = np.array(still["GaussianSplats3D:centers"])
    means = room.params["means"].numpy()
    np.testing.assert_allclose(centres, means, atol=1e-5)
    counts: dict[str, int] = {}
    for entity in (splats_entity(0), people_splats_entity(0)):
        clip = cells(entity)
        assert clip["AnimatedSogSplats3D:frame_origin"] == [41.0]
        counts[entity] = parse_asog(bytes(clip["AnimatedSogSplats3D:asog"]), "take").manifest.count
    assert counts[people_splats_entity(0)] == len(people.params["means"]) == counts[splats_entity(0)] - len(means)


def test_people_of_another_number_of_frames_are_refused(tmp_path: Path) -> None:
    from studiorecon.contract import checkpoint_file
    from studiorecon.scene import build_scene

    people_model(synthetic_scene(frames=8)).save(checkpoint_file(tmp_path, "people_w000", "take"))
    with pytest.raises(ValueError, match="8 frames"):
        build_scene(tmp_path, "take", 0, (1, 10))


@pytest.mark.integration
def test_a_render_shows_the_room_behind_the_people() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from open4dgs.trigs_adapter import TrainedClip

    from studiorecon.scene import join_models

    scene = synthetic_scene(frames=8, size=(320, 240))
    room, people = (TrainedClip.from_params(dict(m.params), m.meta, torch.device("cuda")) for m in (room_model(scene), people_model(scene)))
    # The floor reaches in front of the feet; without it, all of the room is behind the people.
    room = room.with_params({name: value[room.params["means"][:, 2] > 0.05] for name, value in room.params.items()})
    noise = torch.Generator("cuda").manual_seed(0)
    for model in (room, people):  # view-dependent colours, so that a mixed-up SH band shows
        model.params["shN"].normal_(0.0, 0.05, generator=noise)
    joined = join_models(room, people)
    for camera in range(4):
        for frame in (0, 4, 7):
            behind, _ = room.render(room.cameras, camera, 0)
            front, alpha = people.render(people.cameras, camera, frame)
            assert float(alpha.max()) > 0.9
            got, _ = joined.render(joined.cameras, camera, frame)
            # gsplat leaves out the splat that takes a ray's transmittance below 1e-4; at opacity 0.982 that is up to 0.0056.
            assert float((got - (front + (1.0 - alpha) * behind)).abs().max()) < 6e-3
