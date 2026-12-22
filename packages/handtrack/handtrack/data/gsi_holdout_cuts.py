"""The KeyNet holdout of GSI RoboCap-10k (mix-2's primary test set): ``random.Random(0).sample`` of 16 of the frozen held-out
episodes (``configs/detector_holdout_mix2.json``, whole hf_shards), every camera, 12 frames evenly spread over each episode's
``frame_index`` range (inset 15 frames). Frozen 2026-12-01 before any mix-2 model was scored."""

from handtrack.data.keynet_holdout_cuts import HoldoutCut

GSI_ROBOCAP: str = "dataforge.full.gsi-robocap"
GSI_HOLDOUT_SEGMENTS: tuple[str, ...] = (
    "gsi-robocap__ep_15153fabbc702f39185aa999",
    "gsi-robocap__ep_259c1485aa06307aaefb98c4",
    "gsi-robocap__ep_365abbceeeb013130167c94f",
    "gsi-robocap__ep_56bbf282540af7f0d64c3509",
    "gsi-robocap__ep_64de4ef1d2e0c016d2378a11",
    "gsi-robocap__ep_6f0436d0d37e04d83bf9bf31",
    "gsi-robocap__ep_77df4856711e6f11932d343e",
    "gsi-robocap__ep_9399ca8186a25a1405044855",
    "gsi-robocap__ep_9aeee5afa34466d05aef930a",
    "gsi-robocap__ep_a24d88f1f5ef3a3f89a465a1",
    "gsi-robocap__ep_a5ed44964800826eae844252",
    "gsi-robocap__ep_bcf122ac36d075c42630a435",
    "gsi-robocap__ep_bf1a171dfb1ccd244f6ae3d3",
    "gsi-robocap__ep_cb70264e8936bcd689e0b23c",
    "gsi-robocap__ep_ce55e24ab589206b78011270",
    "gsi-robocap__ep_e7b2d18bd2b8072276a061b5",
)
GSI_HOLDOUT_FRAMES: tuple[tuple[int, ...], ...] = (
    (15, 47, 79, 111, 143, 175, 208, 240, 272, 304, 336, 368),
    (15, 92, 170, 247, 324, 402, 479, 557, 634, 711, 789, 866),
    (15, 81, 148, 214, 280, 346, 413, 479, 545, 611, 678, 744),
    (15, 81, 146, 212, 277, 343, 408, 474, 539, 605, 670, 736),
    (15, 51, 88, 124, 161, 197, 234, 270, 307, 343, 380, 416),
    (15, 58, 101, 144, 187, 230, 274, 317, 360, 403, 446, 489),
    (15, 40, 65, 91, 116, 141, 166, 191, 216, 242, 267, 292),
    (15, 45, 75, 105, 135, 165, 194, 224, 254, 284, 314, 344),
    (15, 138, 261, 384, 507, 630, 753, 876, 999, 1122, 1245, 1368),
    (15, 165, 316, 466, 617, 767, 918, 1068, 1219, 1369, 1520, 1670),
    (15, 84, 153, 223, 292, 361, 430, 499, 568, 638, 707, 776),
    (15, 103, 190, 278, 366, 453, 541, 628, 716, 804, 891, 979),
    (15, 54, 93, 132, 171, 210, 248, 287, 326, 365, 404, 443),
    (15, 118, 220, 323, 426, 528, 631, 733, 836, 939, 1041, 1144),
    (15, 225, 435, 645, 855, 1065, 1276, 1486, 1696, 1906, 2116, 2326),
    (15, 40, 65, 91, 116, 141, 166, 191, 216, 242, 267, 292),
)
GSI_HOLDOUT_CUTS: tuple[HoldoutCut, ...] = tuple(HoldoutCut(s, c, GSI_HOLDOUT_FRAMES[s]) for s in range(len(GSI_HOLDOUT_SEGMENTS)) for c in range(6))
