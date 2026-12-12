"""Dataset registry: the keys become tyro subcommands on every dataforge verb. Importing it imports every dataset."""

from __future__ import annotations

import tyro

from dataforge.datasets.aria_gen2_pilot import AriaGen2PilotConfig
from dataforge.datasets.arkitscenes import ArkitscenesConfig
from dataforge.datasets.asl_euroc import EurocConfig
from dataforge.datasets.asl_tumvi import TumViConfig
from dataforge.datasets.assembly101 import Assembly101Config
from dataforge.datasets.base import DataforgeDatasetConfig
from dataforge.datasets.egoexo4d import Egoexo4dConfig
from dataforge.datasets.epfl import EpflConfig
from dataforge.datasets.form_hoi import FormHoiConfig
from dataforge.datasets.gen_humanego import GenHumanEgoConfig
from dataforge.datasets.genrobot import GenrobotConfig
from dataforge.datasets.gsi_robocap import GsiRobocapConfig
from dataforge.datasets.harmony4d import Harmony4dConfig
from dataforge.datasets.hocap import HocapConfig
from dataforge.datasets.hot3d import Hot3dAriaConfig, Hot3dQuest3Config
from dataforge.datasets.insta360 import Insta360Config
from dataforge.datasets.lamaria import LamariaConfig
from dataforge.datasets.mamma import MammaConfig
from dataforge.datasets.msd import MsdConfig
from dataforge.datasets.robocap import RobocapConfig
from dataforge.datasets.selfcap import SelfcapConfig
from dataforge.datasets.show3d import Show3dConfig
from dataforge.datasets.tartanair import TartanAirConfig
from dataforge.datasets.umetrack import UmetrackConfig
from dataforge.datasets.vslam_lab import VslamLabConfig
from dataforge.datasets.wildcap import WildcapConfig

dataset_defaults: dict[str, DataforgeDatasetConfig] = {
    config.command: config
    for config in (
        AriaGen2PilotConfig(),
        ArkitscenesConfig(),
        Assembly101Config(),
        Egoexo4dConfig(),
        EpflConfig(),
        EurocConfig(),
        FormHoiConfig(),
        GenHumanEgoConfig(),
        GenrobotConfig(),
        GsiRobocapConfig(),
        Harmony4dConfig(),
        HocapConfig(),
        Hot3dAriaConfig(),
        Hot3dQuest3Config(),
        Insta360Config(),
        LamariaConfig(),
        MammaConfig(),
        MsdConfig(),
        RobocapConfig(),
        SelfcapConfig(),
        Show3dConfig(),
        TartanAirConfig(),
        TumViConfig(),
        UmetrackConfig(),
        VslamLabConfig(),
        WildcapConfig(),
    )
}
"""Every dataset dataforge knows about, keyed by its CLI subcommand (``config.command``).

``config.name`` — the recording-id prefix; the catalog dataset is ``dataforge-<name>`` — equals the command for fixed datasets and
is derived per instance where one command serves several layouts: wildcap
(``wildcap-<corpus>``), msd (``msd-<device>``), mamma (``mamma-<family>``), vslam-lab
(``vslam-lab-<benchmark>``) and tartanair (``tartanair-<camera set>``)."""

DatasetUnion = tyro.extras.subcommand_type_from_defaults(dataset_defaults, prefix_names=False)
"""Config type every verb's ``Config.dataset`` field uses (one tyro subcommand per registry key).

Deliberately unannotated. The helper returns an ``Annotated[...] |
Annotated[...]`` union, so a ``type[DataforgeDatasetConfig]`` annotation makes
beartype's claw reject the global, while a ``TypeAlias`` annotation makes
pyrefly reject the call in an annotation position.
"""

AnnotatedDatasetUnion = tyro.conf.OmitSubcommandPrefixes[DatasetUnion]
"""``DatasetUnion`` without tyro's per-subcommand flag prefixes."""
