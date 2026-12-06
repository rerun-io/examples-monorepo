"""dataforge's copy of the DepthVideoStream descriptors stays a subset of depth-video-viewer's, the source of truth.

dataforge cannot depend on depth-video-viewer yet: adding it was a PyPI-only re-lock, which dropped pixi's conda source
records (prefix-dev/pixi#7215). So ``dataforge/depth_video.py`` repeats the archetype name and the field names that
``depth_video_viewer/log.py`` writes and the viewer extension reads. This test reads both sources as text, so it needs
neither package installed.
"""

import re
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
VIEWER: Path = REPO_ROOT / "packages/depth-video-viewer/depth_video_viewer/log.py"
DATAFORGE: Path = REPO_ROOT / "packages/dataforge/dataforge/depth_video.py"
FIELD: re.Pattern[str] = re.compile(r'described\(.*,\s*"(\w+)"\)')
"""A field name: the last string argument of a ``described(...)`` / ``_described(...)`` call, on one line."""
ARCHETYPE: re.Pattern[str] = re.compile(r'^ARCHETYPE(?:: str)? = "([^"]+)"', re.M)


def test_dataforge_writes_only_fields_the_viewer_writes_under_its_archetype() -> None:
    viewer: str = VIEWER.read_text()
    dataforge: str = DATAFORGE.read_text()
    assert ARCHETYPE.findall(dataforge) == ARCHETYPE.findall(viewer), "dataforge/depth_video.py and depth_video_viewer/log.py name the same archetype"
    viewer_fields: set[str] = set(FIELD.findall(viewer))
    dataforge_fields: set[str] = set(FIELD.findall(dataforge))
    assert {"codec", "sample", "meter", "color_reference"} <= dataforge_fields, dataforge_fields
    assert dataforge_fields <= viewer_fields, f"fields depth-video-viewer does not write: {sorted(dataforge_fields - viewer_fields)}"
