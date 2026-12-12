"""simplecv.data.skeleton.mhr70: SAM 3D Body's 70 MHR keypoints.

Upstream's order is checked against ``sam_3d_body`` itself by posekit's ``test_mhr70_matches_upstream``; these checks
need no upstream package.
"""

from simplecv.data.skeleton.mhr70 import MHR70_LINKS, MHR70_NAMES


def test_mhr70_is_70_unique_names_with_links_inside() -> None:
    """Catches a dropped, duplicated or added keypoint, or a link to an index past the skeleton."""
    assert len(MHR70_NAMES) == 70 and len(set(MHR70_NAMES)) == 70
    assert all(0 <= joint < 70 for link in MHR70_LINKS for joint in link)
    assert len(set(MHR70_LINKS)) == len(MHR70_LINKS)


def test_mhr70_anchor_indices() -> None:
    """Catches a reorder: every MHR overlay, joint table and keypoint loss indexes MHR-70 by position (body, right hand
    21-41 with its wrist last, left hand 42-62, then arm and neck points)."""
    anchors: dict[int, str] = {0: "nose", 5: "left_shoulder", 9: "left_hip", 13: "left_ankle", 41: "right_wrist", 62: "left_wrist", 69: "neck"}
    assert {index: MHR70_NAMES[index] for index in anchors} == anchors
