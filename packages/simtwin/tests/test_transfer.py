from pathlib import Path

from simtwin.blueprint import layout
from simtwin.page_gen import Config, build


def test_hook_blueprint(tmp_path: Path) -> None:
    import rerun as rr

    path = tmp_path / "hook.rbl"
    layout(object_id="big_fish_hook").save("dataforge", path)
    reader = rr.chunk.RrdReader(path)
    data = "\n".join(str(c.to_record_batch().to_pydict()) for c in reader.stream(store=reader.blueprints()[0]))
    assert "/objects/big_fish_hook/tracked" in data
    assert "blue_trash_can" not in data


def test_optional_transfer(tmp_path: Path) -> None:
    build(Config(out=tmp_path, ep2_dir=None))
    assert "Transfer check" not in (tmp_path / "site/index.html").read_text()


def test_room_transform() -> None:
    import numpy as np
    from scipy.spatial.transform import Rotation

    from simtwin.apis.transfer import room_transform

    source = np.tile(np.eye(4), (4, 1, 1))
    source[:, :3, 3] = np.arange(12).reshape(4, 3)
    expected = np.eye(4)
    expected[:3, :3] = Rotation.from_rotvec([0.2, 0.1, -0.3]).as_matrix()
    expected[:3, 3] = [1, 2, 3]
    transform, residual = room_transform(expected @ source, source)
    np.testing.assert_allclose(transform, expected, atol=1e-12)
    assert residual < 1e-9


def test_transfer_section(tmp_path: Path) -> None:
    import numpy as np

    from simtwin.apis.transfer import ShellEval, TransferReport
    from simtwin.types import PersonEvalReport, save_json_record

    actor = PersonEvalReport(
        "trial", "soma", 1, 3, 1, "", None, "", True, 1, 0.7, 0.8, {"front": 0.7}, {"front": 0.8}, 22.0, 17.0, 80.0, 90.0, 4.0, 10.0
    )
    shell = ShellEval("source", "trial", np.eye(4).tolist(), 8.5, 3.2, 58.1, 100, 100)
    save_json_record(TransferReport(shell, actor, ("Use the object ID",)), tmp_path / "ep2_transfer.json")
    build(Config(out=tmp_path, ep2_dir=tmp_path))
    html = (tmp_path / "site/index.html").read_text()
    assert "Transfer check" in html and "0.7 → 0.8" in html and "22 → 17" in html
    assert "<li>Use the object ID</li>" in html and "omitted February furniture" in html
