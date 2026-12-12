"""SAM 3D Body's 70 MHR keypoints (upstream ``sam_3d_body.metadata.mhr70.pose_info``, b5c765a)."""

MHR70_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_big_toe", "left_small_toe", "left_heel", "right_big_toe",
    "right_small_toe", "right_heel", "right_thumb4", "right_thumb3", "right_thumb2", "right_thumb_third_joint", "right_forefinger4",
    "right_forefinger3", "right_forefinger2", "right_forefinger_third_joint", "right_middle_finger4", "right_middle_finger3",
    "right_middle_finger2", "right_middle_finger_third_joint", "right_ring_finger4", "right_ring_finger3", "right_ring_finger2",
    "right_ring_finger_third_joint", "right_pinky_finger4", "right_pinky_finger3", "right_pinky_finger2", "right_pinky_finger_third_joint",
    "right_wrist", "left_thumb4", "left_thumb3", "left_thumb2", "left_thumb_third_joint", "left_forefinger4", "left_forefinger3",
    "left_forefinger2", "left_forefinger_third_joint", "left_middle_finger4", "left_middle_finger3", "left_middle_finger2",
    "left_middle_finger_third_joint", "left_ring_finger4", "left_ring_finger3", "left_ring_finger2", "left_ring_finger_third_joint",
    "left_pinky_finger4", "left_pinky_finger3", "left_pinky_finger2", "left_pinky_finger_third_joint", "left_wrist", "left_olecranon",
    "right_olecranon", "left_cubital_fossa", "right_cubital_fossa", "left_acromion", "right_acromion", "neck",
)
MHR70_LINKS: tuple[tuple[int, int], ...] = (
    (13, 11), (11, 9), (14, 12), (12, 10), (9, 10), (5, 9), (6, 10), (5, 6), (5, 7), (6, 8), (7, 62), (8, 41), (1, 2), (0, 1), (0, 2), (1, 3),
    (2, 4), (3, 5), (4, 6), (13, 15), (13, 16), (13, 17), (14, 18), (14, 19), (14, 20), (62, 45), (45, 44), (44, 43), (43, 42), (62, 49),
    (49, 48), (48, 47), (47, 46), (62, 53), (53, 52), (52, 51), (51, 50), (62, 57), (57, 56), (56, 55), (55, 54), (62, 61), (61, 60), (60, 59),
    (59, 58), (41, 24), (24, 23), (23, 22), (22, 21), (41, 28), (28, 27), (27, 26), (26, 25), (41, 32), (32, 31), (31, 30), (30, 29), (41, 36),
    (36, 35), (35, 34), (34, 33), (41, 40), (40, 39), (39, 38), (38, 37),
)
