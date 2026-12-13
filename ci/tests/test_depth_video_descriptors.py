"""Keep SimpleCV depth and segmentation descriptors in step with depth-video-viewer.

The writers (dataforge's depth layers, prompt-da's PromptDA layer) cannot depend on depth-video-viewer yet: adding it was a
PyPI-only re-lock, which dropped pixi's conda source records (prefix-dev/pixi#7215). So ``simplecv/depth_video.py``
repeats the archetype name and the field names that ``depth_video_viewer/log.py`` writes and the viewer extension reads.
The one field it adds, ``is_keyframe``, is for the Rerun dataloader (``VideoFrameDecoder`` fetches a frame's window from
its keyframe). The viewer finds keyframes in the bitstream. Segmentation writers share the required fields and omit
optional styling. These tests read source as text and need neither package installed.
"""

import re
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
VIEWER: Path = REPO_ROOT / "packages/depth-video-viewer/depth_video_viewer/log.py"
WRITER: Path = REPO_ROOT / "packages/simplecv/simplecv/depth_video.py"
DATALOADER_FIELDS: set[str] = {"is_keyframe"}
"""Fields only the Rerun dataloader reads."""
FIELD: re.Pattern[str] = re.compile(r'described\(.*,\s*"(\w+)"\)')
"""A field name: the last string argument of a ``described(...)`` / ``_described(...)`` call, on one line."""
ARCHETYPE: re.Pattern[str] = re.compile(r'^ARCHETYPE(?:: str)? = "([^"]+)"', re.M)


def test_simplecv_writes_only_fields_the_viewer_writes_under_its_archetype() -> None:
    """An unknown depth descriptor silently drops a field from the viewer."""
    viewer: str = VIEWER.read_text()
    writer: str = WRITER.read_text()
    assert ARCHETYPE.findall(writer) == ARCHETYPE.findall(viewer), "simplecv/depth_video.py and depth_video_viewer/log.py name the same archetype"
    viewer_fields: set[str] = set(FIELD.findall(viewer))
    writer_fields: set[str] = set(FIELD.findall(writer))
    assert {"codec", "sample", "meter", "color_reference", "is_keyframe"} <= writer_fields, writer_fields
    extra: set[str] = writer_fields - viewer_fields - DATALOADER_FIELDS
    assert not extra, f"fields depth-video-viewer does not write: {sorted(extra)}"


def segmentation_descriptors(source: str) -> dict[str, set[tuple[str, str]]]:
    """Collect each segmentation archetype's fields and built-in component types."""
    assert 'rr.ComponentDescriptor(f"{name}:{field}", archetype=f"rerun.archetypes.{name}", component_type=batch.component_type())' in source
    descriptors: dict[str, set[tuple[str, str]]] = {}
    for function in re.split(r"^def ", source, flags=re.M):
        name = re.search(r'name: str = "(\w+)"', function)
        if name:
            descriptors[name[1]] = set(re.findall(r'_field\(name, "(\w+)", rr.components\.(\w+Batch)\(', function))
    return descriptors


def test_segmentation_fields_match_the_viewer() -> None:
    """A renamed field, swapped batch type, or drifted PNG codec makes masks unreadable or invisible."""
    viewer_src: str = VIEWER.with_name("segmentation.py").read_text()
    writer_src: str = WRITER.with_name("segmentation_media.py").read_text()
    viewer = segmentation_descriptors(viewer_src)
    writer = segmentation_descriptors(writer_src)
    assert {name: len(fields) for name, fields in viewer.items()} == {"EncodedSegmentationImage": 2}
    assert writer == viewer
    viewer_codec: str = viewer_src.split("def log_encoded_segmentation_image", 1)[0]
    writer_codec: str = writer_src.split("def log_encoded_segmentation_images", 1)[0]
    assert writer_codec == viewer_codec, "segmentation PNG codec and _field helper must stay identical"
