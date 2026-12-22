"""DetNet sees every camera as stored, the way the device delivers it: the cameras the removed ``UPRIGHT_TURNS`` turned (UmeTrack 1-3,
GSI 2-3) and the Quest 3 portrait cameras the legacy letterbox turns sideways keep their orientation, in pixels and in labels."""
import pytest

from handtrack.data.rerun_source import camera_field, source_spec
from handtrack.geometry.letterbox import detnet_letterbox


@pytest.mark.parametrize(("dataset", "camera", "width", "height"), [
    ("dataforge.full.umetrack", 3, 640, 480),  # was turned twice
    ("dataforge.full.gsi-robocap", 2, 1920, 1080),  # was turned twice
    ("dataforge.full.show3d", 0, 1024, 1280),  # portrait: the legacy letterbox turns it once
    ("dataforge.full.hot3d-quest3", 1, 512, 640),  # portrait: the legacy letterbox turns it once
])
def test_detnet_input_keeps_the_camera_as_stored(dataset: str, camera: int, width: int, height: int) -> None:
    torch = pytest.importorskip("torch")
    from simplecv.rerun_dataloader import KeyedBatchNvdecDecoder

    field = camera_field(source_spec(dataset, 0), camera, torch.device("cpu"))
    assert isinstance(field.decode, KeyedBatchNvdecDecoder) and field.decode.transform is not None
    rgb = torch.zeros((1, 3, height, width), dtype=torch.uint8)
    rgb[..., : height // 2, : width // 2] = 200  # a bright top-left quarter stays top-left unless the input is turned
    image = field.decode.transform(rgb)[0]  # DetNet's pooled input: the net frame averaged 4 x 4
    box = detnet_letterbox(width, height)
    left, top = int(box.pad_x) // 4, int(box.pad_y) // 4
    right, bottom = (int(box.pad_x) + round(width * box.scale)) // 4, (int(box.pad_y) + round(height * box.scale)) // 4
    assert box.quarter_turns == 0 and image.shape == (120, 160)
    if height > width:
        assert left > 0 and box.pad_y == 0  # portrait stays portrait: bars left and right
    mid_x, mid_y = (left + right) // 2, (top + bottom) // 2
    assert image[top + 1 : mid_y - 1, left + 1 : mid_x - 1].float().mean() > 150.0
    assert image[mid_y + 1 : bottom - 1, mid_x + 1 : right - 1].float().mean() < 1.0


PORTRAIT: tuple[int, int] = (1024, 1280)  # SHOW3D's Quest 3 camera, which the legacy letterbox turns sideways
HAND_UV: tuple[float, float] = (287.0, 340.0)  # a hand in the camera's top-left quarter


def test_the_coco133_label_producer_places_a_portrait_hand_as_stored() -> None:
    import dataclasses

    import numpy as np
    import pyarrow as pa
    import torch

    from handtrack.data.label_fields import LabelColumns, LabelRows
    from handtrack.data.rerun_source import coco133_row_labels
    from handtrack.labels.coco2d import COCO_SLOTS

    spec = dataclasses.replace(source_spec("dataforge.full.gsi-robocap", 0), cameras=("/world/rig_00/cam_00",))
    uv = np.full((1, 133, 2), np.nan, dtype=np.float32)
    weight = np.zeros((1, 133), dtype=np.float32)
    for k, slot in enumerate(COCO_SLOTS):  # the left hand's keypoints in a 40 px cluster around HAND_UV
        uv[0, slot] = (HAND_UV[0] + (k % 5) * 10.0 - 20.0, HAND_UV[1] + (k // 5) * 10.0 - 20.0)
        weight[0, slot] = 1.0
    present = np.ones(1, dtype=bool)
    rows = LabelRows(frames=np.array([0], dtype=np.int64), columns={
        "uv": (uv, present), "w": (weight, present),
        "cl": (np.ones((1, 1), dtype=np.float32), present), "cr": (np.zeros((1, 1), dtype=np.float32), present)})
    columns = LabelColumns(uv=("uv",), uv_weight=("w",), confidence=("cl", "cr"), score=None, mano=None, xyz=None, xyz_weight=None,
                           rig_translation=None, rig_rotation=None, meshes=None)
    statics = pa.table({f"{spec.cameras[0]}/pinhole:Pinhole:resolution": [[[float(PORTRAIT[0]), float(PORTRAIT[1])]]]})
    labels = coco133_row_labels(spec, columns, rows, statics, None)
    centre = labels.circles[0, 0, 0, :2]
    expected = detnet_letterbox(*PORTRAIT).to_net(torch.tensor([HAND_UV]))[0]
    assert float(centre[0]) < 320.0 and float(centre[1]) < 240.0  # top-left stays top-left (the legacy map moves it to the top right)
    assert torch.allclose(centre, expected, atol=12.0)


def _portrait(frames: int = 12):
    """``test_stream``'s fake one-camera segment as a SHOW3D-like portrait camera: legacy letterboxes (turned), a bright top-left
    quarter in every frame and the left hand at ``HAND_UV``."""
    import dataclasses

    import torch
    from test_stream import _fake_segment, _FakeVideo

    from handtrack.geometry.letterbox import letterbox_for

    info, data = _fake_segment("portrait", 1)
    width, height = PORTRAIT
    rig = dataclasses.replace(data.rig, image_size=torch.tensor([[float(width), float(height)]]), principal=torch.tensor([[width / 2, height / 2]]))
    poses = data.timeline.poses
    depth: float = 0.4
    offset = torch.tensor([(HAND_UV[0] - width / 2) * depth / 300.0, (HAND_UV[1] - height / 2) * depth / 300.0, depth])
    left = dataclasses.replace(poses[0], translation=offset.expand(frames, 3).clone())
    timeline = dataclasses.replace(data.timeline, poses=(left, poses[1]))

    def decode(marker: int, indices: list[int]) -> torch.Tensor:
        images = torch.zeros((len(indices), 3, height, width), dtype=torch.uint8)
        images[..., : height // 2, : width // 2] = 200
        return images

    video = _FakeVideo(data.videos[0].index.t_ns, 1, decode)
    return info, dataclasses.replace(data, rig=rig, letterboxes=(letterbox_for(width, height),), timeline=timeline, videos=(video,))


def test_nets_both_gives_detnet_a_portrait_camera_as_stored() -> None:
    from handtrack.data.stream import CatalogStream, StreamConfig

    info, data = _portrait()
    assert data.letterboxes[0].quarter_turns == 1  # KeyNet's legacy map turns this camera
    config = StreamConfig(device="cpu", nets="both", producers=1, fetchers=1, detnet_buffer=64, keynet_buffer=256, detnet_batch_size=4,
                          keynet_batch_size=4, min_fill=0.0)
    with CatalogStream(config, segments=(info,), read_segment=lambda _: data) as stream:
        stream.start_epoch(0)
        batch = stream.next_detnet_batch()
        assert batch is not None
        pooled = batch.pooled[0, 0]  # 120 x 160: the portrait camera as stored has bars left and right (32 pooled columns each)
        assert float(pooled[:, :30].max()) == 0.0 and float(pooled[:, 130:].max()) == 0.0
        assert float(pooled[5:55, 36:75].mean()) > 0.7 and float(pooled[65:115, 85:125].max()) == 0.0  # bright quarter top-left
        hands = batch.circle[batch.circle_mask]
        assert len(hands) and bool((hands[:, 0] < 0.5).all()) and bool((hands[:, 1] < 0.5).all())  # the hand labelled top-left too


def test_detnet_alone_sees_a_portrait_camera_as_stored_beside_the_tracker() -> None:
    import dataclasses

    import numpy as np
    import torch

    from handtrack.data.catalog import SHOW3D
    from handtrack.data.segment_labels import segment_labels
    from handtrack.geometry.letterbox import as_stored, map_circles
    from handtrack.models.detnet import Detections
    from handtrack.oracle import GroundTruthViews, OracleKeypoints
    from handtrack.pipeline import SegmentData, detnet_alone_track, run_tracker
    from handtrack.results import BoxSource, TrackMetadata
    from handtrack.tracker import DetNetDetector, Tracker

    info, data = _portrait(4)
    rig = dataclasses.replace(data.rig, names=("/world/rig_01/cam_00", "/world/rig_01/cam_01"), image_size=data.rig.image_size.repeat(2, 1),
                              cam_from_rig=data.rig.cam_from_rig.repeat(2, 1, 1), focal=data.rig.focal.repeat(2, 1), principal=data.rig.principal.repeat(2, 1))
    letterboxes = data.letterboxes * 2  # SHOW3D's two portrait cameras
    rows = np.arange(4, dtype=np.int64)
    segment = SegmentData(info=info, rig=rig, letterboxes=letterboxes, timeline=data.timeline,
                          labels=segment_labels(data.timeline, rig, letterboxes, rows, False), videos=data.videos * 2)
    seen: list[torch.Tensor] = []

    class Spy(DetNetDetector):
        def __init__(self) -> None:
            pass

        def __call__(self, images, frame, cameras) -> Detections:
            seen.append(images)
            b: int = images.shape[0]
            circle = torch.tensor([[200.0, 100.0, 20.0], [0.0, 0.0, 0.0]]).expand(b, 2, 3).clone()
            return Detections(circle=circle, probability=torch.tensor([[1.0, 0.0]]).expand(b, 2).clone(),
                              present=torch.tensor([[True, False]]).expand(b, 2).clone(), box=torch.zeros(b, 2, 4))

    detnet = Spy()  # one learned DetNet for the tracker and DetNet-alone, as run_pipeline wires it
    tracker = Tracker(rig, letterboxes, data.timeline.hand_model, 1.0, detnet, OracleKeypoints(GroundTruthViews.from_labels(segment.labels), 1.0, 0.0, 0.0))
    run = run_tracker(segment, tracker, 4, torch.device("cpu"), detnet)
    assert len(seen) > 4, "the tracker's acquisition called DetNet too"
    for image in torch.cat(seen):  # every DetNet input, tracker and DetNet-alone alike, is the camera as stored, not the tracker's turn
        assert float(image[:, :120].max()) == 0.0 and float(image[20:200, 140:300].float().mean()) > 150.0
    acquired = run.frames[0]  # the tracker's DetNet circle, mapped back into the tracker's (legacy, turned) net frame
    camera = int(acquired.detnet_camera)
    assert int(acquired.box_source[camera, 0]) == int(BoxSource.DETNET)
    expected = map_circles(torch.tensor([200.0, 100.0, 20.0]), as_stored(letterboxes)[camera], letterboxes[camera])
    assert torch.allclose(acquired.circle[camera, 0], expected, atol=1e-4)
    assert run.detnet_alone is not None
    meta = TrackMetadata(segment="portrait", detnet_sha256="random", keynet_sha256="oracle", hand_mode="known", hand_scale=1.0,
                         timings_s={}, dataset=SHOW3D, kind="detnet_alone")
    box = detnet_alone_track(segment, run.detnet_alone, meta).box[0, 0, 0]  # camera pixels, through DetNet's own (unturned) letterbox
    stored = as_stored(segment.letterboxes)[0]
    centre = stored.from_net(torch.tensor([[200.0, 100.0]]))[0]
    assert stored.quarter_turns == 0 and float(centre[0]) < PORTRAIT[0] / 2 and float(centre[1]) < PORTRAIT[1] / 2
    assert np.allclose((box[:2] + box[2:]) / 2, centre.numpy(), atol=1e-3)
