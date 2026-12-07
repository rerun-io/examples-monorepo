"""simplecv's copy of the DepthVideoStream descriptors stays a subset of depth-video-viewer's, the source of truth.

The writers (dataforge's depth layers, prompt-da's PromptDA layer) cannot depend on depth-video-viewer yet: adding it was a
PyPI-only re-lock, which dropped pixi's conda source records (prefix-dev/pixi#7215). So ``simplecv/depth_video.py``
repeats the archetype name and the field names that ``depth_video_viewer/log.py`` writes and the viewer extension reads.
The one field it adds, ``is_keyframe``, is for the Rerun dataloader (``VideoFrameDecoder`` fetches a frame's window from
its keyframe); the viewer finds keyframes in the bitstream. This test reads both sources as text, so it needs neither
package installed.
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
    viewer: str = VIEWER.read_text()
    writer: str = WRITER.read_text()
    assert ARCHETYPE.findall(writer) == ARCHETYPE.findall(viewer), "simplecv/depth_video.py and depth_video_viewer/log.py name the same archetype"
    viewer_fields: set[str] = set(FIELD.findall(viewer))
    writer_fields: set[str] = set(FIELD.findall(writer))
    assert {"codec", "sample", "meter", "color_reference", "is_keyframe"} <= writer_fields, writer_fields
    extra: set[str] = writer_fields - viewer_fields - DATALOADER_FIELDS
    assert not extra, f"fields depth-video-viewer does not write: {sorted(extra)}"
