"""MAMMA (MPI's markerless multi-person capture release): one command, one catalog dataset per family.

``--family`` picks the catalog dataset: ``mamma-eval`` (the Singles, Extra and Dance sets, MoSh++ ground truth from
Vicon markers), ``mamma-markerless-dance``, ``mamma-markerless-multiple-people`` and ``mamma-markerless-iphones`` (the
MAMMA model's own predictions). Layers: base (cameras, AV1 video), body_pose, body_mesh, projections, and for eval masks
and markers. The release is read in place (``data/raw/mamma`` in the package by default; ``DATAFORGE_RAW_ROOT`` overrides the raw root) and never modified; download only
verifies it and proves a fetch on one or two sequences. See ``docs/mamma.md``.
"""

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import ClassVar, TypeVar

import rerun.blueprint as rrb

from dataforge import blueprints, paths, schema, writing
from dataforge.datasets.base import DataforgeDataset, FrameLimitedConfig, RemoteSequence
from dataforge.datasets.mamma_body import PosedPerson, SmplxBody, fetch_models
from dataforge.datasets.mamma_download import fetch_sequence, verify_release
from dataforge.datasets.mamma_layers import (
    PREDICTIONS,
    Clock,
    write_base,
    write_body_mesh,
    write_body_pose,
    write_eval_visibility,
    write_markers,
    write_masks,
    write_projections,
)
from dataforge.datasets.mamma_source import Family, MammaCamera, MammaSequence, SequenceLabels, discover_sequences, read_camera
from dataforge.datasets.mamma_syn_source import SynFamily
from dataforge.identity import SequenceIdentity

PANES: int = 8
"""Camera panes per tab of the default layout; a rig of more than 16 cameras shows every n-th one (Pablo, 2026-10-10)."""
VISIBLE_3D_VIDEOS: int = 4
"""Rigs with more cameras log their videos into the 3D view hidden (toggle them in the blueprint panel): the iPhones show theirs."""
IOI_CAMERAS: list[str] = [f"IOI_{number:02d}" for number in range(1, 33)]
FAMILY_CAMERAS: dict[Family, list[str]] = {
    "eval": IOI_CAMERAS,
    "markerless-dance": IOI_CAMERAS,
    "markerless-multiple-people": IOI_CAMERAS,
    "markerless-iphones": ["A001", "B001", "C001", "D001"],
}
"""Every camera a rig of the family can have, in rig order (eval Dance 32, Singles and Extra the first 16): every release sequence
numbers its cameras without a gap (all 251, 2026-10-26), so the catalog layouts name the panes, and their scene rules cover every
camera (rules on absent entities do nothing)."""
SCENE_EYE: rrb.EyeControls3D = rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital)


def pane_rigs(cameras: int) -> list[int]:
    """The rigs a layout gives a pane: all of a rig of up to 16 cameras, else ``PANES`` evenly spaced ones."""
    return list(range(1, cameras + 1)) if cameras <= 16 else list(range(1, cameras + 1, cameras // PANES))[:PANES]


def scene_view(rigs: int, *, card: bool = False) -> rrb.Spatial3DView:
    """The scene (z up) of a rig of up to ``rigs`` cameras: projections, masks and visibility landmarks stay in the panes, and a
    card drops every video while a layout hides them on rigs of more than ``VISIBLE_3D_VIDEOS`` cameras (a hidden video is not
    decoded)."""
    numbers: range = range(1, rigs + 1)
    contents: list[str] = [
        "+ /world/**",
        *(f"- {schema.coco133_uv_projected_path(rig, 0)}/**" for rig in numbers),
        *(f"- {schema.pinhole_path(rig, 0)}/pred/**" for rig in numbers),  # the markerless families' projections (PREDICTIONS)
        *(f"- {schema.pinhole_path(rig, 0)}/masks/**" for rig in numbers),
        *(f"- {schema.pinhole_path(rig, 0)}/visibility/**" for rig in numbers),
        *(blueprints.video_exclusions((rig, 0) for rig in numbers) if card else []),
    ]
    return rrb.Spatial3DView(
        name="Scene",
        origin="/world",
        contents=contents,
        overrides=None if card or rigs <= VISIBLE_3D_VIDEOS else {schema.video_path(rig, 0): rrb.EntityBehavior(visible=False) for rig in numbers},
        eye_controls=SCENE_EYE,
    )


def layout(names: list[str], panes: list[int] | None = None) -> rrb.Blueprint:
    """The scene above tabs of ``PANES`` camera panes, for ``panes`` of the rigs (``pane_rigs`` by default). The visibility
    landmarks start hidden in the panes, where their dots cover the people (the blueprint panel shows them)."""
    views: list[rrb.Spatial2DView] = [
        rrb.Spatial2DView(name=names[rig - 1], origin=pinhole, overrides={f"{pinhole}/visibility": rrb.EntityBehavior(visible=False)})
        for rig in panes or pane_rigs(len(names))
        for pinhole in [schema.pinhole_path(rig, 0)]
    ]
    return blueprints.exoego_blueprint(scene_view(len(names)), ego_panes=[], exo_panes=views, per_tab=PANES)


@dataclass
class MammaConfig(FrameLimitedConfig):
    """The MAMMA release as the MPI downloader lays it out (``mamma_eval_*``, ``mamma_markerless_*`` beside each other)."""

    command: ClassVar[str] = "mamma"
    """Registry key and CLI subcommand; ``--family`` picks the catalog dataset."""
    _target: type = field(default_factory=lambda: MammaDataset)
    family: Family | SynFamily = "eval"
    """Catalog family to work on; also the catalog dataset (``dataforge-mamma-<family>``). ``syn`` and ``syn-bedlam`` are MammaSyn."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "mamma")
    """Release root, read only."""
    model_root: Path = field(default_factory=lambda: paths.raw_root() / "mamma-body-models")
    """Where the SMPL-X model files go (``dataforge-download mamma`` fetches them)."""
    sequences: tuple[str, ...] | None = None
    """Sequence keys (``singles/230929_WhiteRabbit_CatchBall_50048_1``, ``indoors/crossing_arms``); None selects all."""
    index_root: Path = field(default_factory=lambda: paths.raw_root() / "mamma-syn-index")
    """MammaSyn: where each sequence directory's shard index is cached (local disk; rebuilt when a shard changes)."""
    fetch_into: Path | None = None
    """Download: also fetch the ``sequences`` from the MPI server into this directory and compare every file with the release
    copy, as a proof that the download path works (needs MAMMA_USERNAME and MAMMA_PASSWORD). Never the whole release."""

    @property
    def name(self) -> str:
        """Identity ``dataset`` part, and the catalog dataset after the ``dataforge-`` prefix: one per family."""
        return f"{self.command}-{self.family}"

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Per family, three of its smallest sequences that differ in what they ship."""
        smoke: dict[Family | SynFamily, tuple[str, ...]] = {
            "eval": (
                "singles/230929_WhiteRabbit_CatchBall_50048_1",  # Singles: 16 cameras (0.49 GB)
                "extra/070525_BedlamLab_Eval_WarmUp_00202_1",  # Extra: the only set with markers (0.38 GB)
                "dance/250225_WestCoastSwing_Improv22_03675_03676_1",  # Dance: 32 cameras, per-vertex visibility, two people (0.45 GB)
            ),
            "markerless-dance": (
                "140725_Breakdancemarkers_Improv_2_03686_1_1_1",  # the smallest (0.29 GB), one dancer
                "050825_WestCoastSwing_UnderArmTurn_03688_03689_1",  # a couple dance (0.36 GB)
                "140725_Breakdancemarkers_Improv_3_03684_03686_1_2",  # two breakdancers (0.36 GB)
            ),
            "markerless-multiple-people": (
                "260216_MultiMama_3_hands_stack_huddle_110001_1",  # the smallest (0.25 GB), 3 people
                "260216_MultiMama_4_pass_clap_111010_1",  # 4 people (0.29 GB)
                "260216_MultiMama_6_pass_clap_111111_1",  # 6 people, the most a sequence holds (0.35 GB)
            ),
            "markerless-iphones": (
                "indoors/crossing_arms",  # converted by the 2026-12-01 smoke run
                "indoors/squatting",  # small indoor one (0.30 GB)
                "outdoors/tapping_on_shoulder",  # the smallest outdoor one (0.26 GB)
            ),
            "syn": (
                "harmony4d_train_1_NC_200_00_contact/be_HsuS3iLSSWWZ_seq_000129",  # Interactions with contact labels (0.31 GB), converted 2026-12-01
                "inter-x_train_close_1_NC_200_01_contact/be_af61iKDVT4Gi_seq_000119",  # a close couple, converted 2026-12-01
                "interhand_2-6_NC_200_01/be_LGVHtwB-Rwek_seq_000108",  # Hands: the smallest of its dataset directory (0.96 GB)
            ),
            "syn-bedlam": (
                "20221024_10_100_batch01handhair_zoom_suburb_d/seq_000000",  # the clip the download proof fetched (zoom camera)
                "20221019_1_250_highbmihand_closeup_suburb_c/seq_000000",  # a closeup batch: shipped turned a quarter, turned back
                "20221024_3-10_100_batch01handhair_static_highSchoolGym/seq_000000",  # static camera, 3-10 people (the smallest batch)
            ),
        }
        return smoke[self.family]

    def setup(self) -> DataforgeDataset:
        """The MPI families' dataset, or MammaSyn's for ``syn`` and ``syn-bedlam``."""
        from dataforge.datasets.mamma_syn import MammaBedlamDataset, MammaSynDataset  # imports this module

        if self.family == "syn":
            return MammaSynDataset(self)
        if self.family == "syn-bedlam":
            return MammaBedlamDataset(self)
        return MammaDataset(self)


SourceT = TypeVar("SourceT")


def select_sequences(config: MammaConfig, pairs: list[tuple[SequenceIdentity, SourceT]], noun: str) -> list[tuple[SequenceIdentity, SourceT]]:  # noqa: UP047 — beartype requires legacy generics
    """``pairs`` narrowed to ``config.sequences`` when given; raises when one of them is not there (``noun``: sequence, clip)."""
    if config.sequences is None:
        return pairs
    missing: set[str] = set(config.sequences) - {identity.sequence_key for identity, _ in pairs}
    if missing:
        raise ValueError(f"{config.name}: no {noun} {sorted(missing)} under {config.root}")
    return [(identity, source) for identity, source in pairs if identity.sequence_key in config.sequences]


def refuse_selection_without_fetch_into(config: MammaConfig) -> None:
    """``download`` verifies the whole release in place and fetches only with ``fetch_into``: a selection without it would be
    accepted and then ignored, so it is refused before any fetch."""
    if config.sequences is not None and config.fetch_into is None:
        raise ValueError(f"dataforge-download mamma --family {config.family} verifies the whole release; --sequences needs --fetch-into")


class MammaDataset(DataforgeDataset[MammaConfig, MammaSequence]):
    """Convert one sequence at a time from the release in place."""

    selects_in_discover = True
    """``discover()`` takes exact sequence keys (``select_sequences``)."""
    download_selects = True
    """``download()`` takes a selection only with ``--fetch-into`` (it refuses one without) and checks every key first."""

    @property
    def family(self) -> Family:
        """The MPI family (``MammaConfig.setup`` gives the MammaSyn families their own dataset)."""
        family: Family | SynFamily = self.config.family
        if family == "syn" or family == "syn-bedlam":
            raise ValueError(f"{family} is a MammaSyn family: MammaConfig.setup builds MammaSynDataset for it")
        return family

    layers = (
        paths.BASE_LAYER,
        paths.BODY_POSE_LAYER,
        paths.BODY_MESH_LAYER,
        paths.PROJECTIONS_LAYER,
        paths.MASKS_LAYER,
        paths.MARKERS_LAYER,
        paths.VISIBILITY_LAYER,
    )
    """masks and visibility only where the release ships them (eval), markers only in eval Extra; register skips a layer no
    segment has."""

    @cached_property
    def body(self) -> SmplxBody:
        return SmplxBody(self.config.model_root)

    def download(self) -> None:
        """Fetch the SMPL-X models and verify the release in place; with ``fetch_into``, prove the MPI download on ``sequences``.

        Every selected key must name a verified sequence before the first proof fetch: a typo fails the run instead of
        shrinking the proof."""
        refuse_selection_without_fetch_into(self.config)
        fetched: int = fetch_models(self.config.model_root)
        sequences, problems = verify_release(self.config.root, self.family)
        print(f"{self.config.name} download: {len(sequences)} sequences verified in place under {self.config.root}; {fetched} SMPL-X file(s) fetched")
        for problem in problems:
            print(f"  problem: {problem}")
        if self.config.fetch_into is not None:
            if self.config.sequences is None:
                raise ValueError("--fetch-into proves the MPI download on chosen sequences: name them with --sequences (the release is ~221 GB)")
            paths.require_outside([self.config.fetch_into], roots=[*paths.NAS_RAW_ROOTS, self.config.root])
            inventory: list[tuple[SequenceIdentity, MammaSequence]] = [(SequenceIdentity(self.config.name, sequence.parts), sequence) for sequence in sequences]
            for identity, sequence in select_sequences(self.config, inventory, "sequence"):
                mismatches: list[str] = fetch_sequence(self.config.root, sequence, self.config.fetch_into)
                problems += mismatches
                print(f"  fetched {identity.sequence_key} from the MPI server: {mismatches or 'identical to the release copy'}")
        if problems:
            raise ValueError(f"{self.config.name}: {len(problems)} problem(s) in the release, listed above")

    final_per_raw = 0.35
    """The full run of 2026-10-11 (all 251 sequences, ``docs/mamma.md`` Timing): 220 GB of release files became 77 GB of rrds.
    Per family it spreads from 0.11 (eval, iPhones) to 0.50 (Dance) and 0.72 (multiple people)."""

    def remote_sequences(self) -> list[RemoteSequence]:
        """The family's sequences in the release under ``root``, sized from the files on disk: the release is read in place (the
        MPI server needs a sign-in), so its local tree is the listing. Grouped by the path above the sequence (``singles``,
        ``indoors``), else by collection; ``files`` is empty, since the release is never deleted."""
        found, _ = discover_sequences(self.config.root, self.family)
        return [
            RemoteSequence(
                "/".join(sequence.parts),
                sum(path.stat().st_size for path in sequence.directory.rglob("*") if path.is_file()),
                (),
                group="/".join(sequence.parts[:-1]) or sequence.collection,
            )
            for sequence in found
        ]

    def discover(self) -> list[tuple[SequenceIdentity, MammaSequence]]:
        found, skipped = discover_sequences(self.config.root, self.family)
        for directory, reason in skipped:
            print(f"  mamma: skipped {directory}: {reason}")
        return select_sequences(self.config, [(SequenceIdentity(self.config.name, sequence.parts), sequence) for sequence in found], "sequence")

    def convert(self, identity: SequenceIdentity, source: MammaSequence, *, force: bool) -> Path:
        """Base, then the body, projection, mask, marker and visibility layers, all from the release in place."""
        targets, pending = self.pending_layers(identity, force=force, roots=[*paths.NAS_RAW_ROOTS, self.config.root])
        # By collection, not by file presence: a missing mask tar or marker file fails its layer instead of skipping it.
        ships: dict[str, bool] = {paths.MASKS_LAYER: source.is_eval, paths.MARKERS_LAYER: source.has_markers, paths.VISIBILITY_LAYER: source.is_eval}
        pending = [layer for layer in pending if ships.get(layer, True)]
        if not pending:
            return targets[paths.BASE_LAYER]
        with self.timer.stage("read"):
            labels: SequenceLabels = source.labels()
            cameras: list[MammaCamera] = [read_camera(source.calibration(camera)) for camera in source.cameras]
        clock: Clock = Clock.of(labels, self.config.frame_limit)
        pred: str | None = PREDICTIONS.get(labels.method)  # the markerless families' bodies are model output
        posed: list[PosedPerson] = []
        if {paths.BODY_POSE_LAYER, paths.BODY_MESH_LAYER, paths.PROJECTIONS_LAYER, paths.VISIBILITY_LAYER} & set(pending):
            with self.timer.stage("smplx"):
                posed = [self.body.pose(person, clock.rows) for person in labels.people]

        self.write_layers(
            identity,
            targets,
            pending,
            {
                paths.BASE_LAYER: lambda recording: write_base(recording, identity, source, labels, cameras, clock, self.timer),
                paths.BODY_POSE_LAYER: lambda recording: write_body_pose(recording, labels.people, labels.method, posed, clock),
                paths.BODY_MESH_LAYER: lambda recording: write_body_mesh(recording, posed, clock, pred=pred),
                paths.PROJECTIONS_LAYER: lambda recording: write_projections(
                    recording,
                    cameras,
                    posed,
                    clock,
                    camera_model="vicon_radial_2 (IOI cameras), pinhole (iPhones)",
                    calibration_source="per-camera release NPZ",
                    pred=pred,
                ),
                paths.MASKS_LAYER: lambda recording: write_masks(recording, source, cameras, len(labels.people), clock),
                paths.MARKERS_LAYER: lambda recording: write_markers(recording, source, clock),
                paths.VISIBILITY_LAYER: lambda recording: write_eval_visibility(recording, source, cameras, labels, posed, self.body.landmark_ids, clock),
            },
            # This sequence's own layout (16 or 32 panes differ within eval), not the family default.
            base_blueprint=layout([c.name for c in cameras]),
        )
        self.timer.capture_s = len(clock.frames) / labels.fps
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        """The family's layout, registered on its catalog dataset; each base rrd embeds its own sequence's. Eval rigs have 16 or
        32 cameras, so eval gives every camera a pane: Dance's IOI_17-IOI_32 fill tabs 3 and 4."""
        names: list[str] = FAMILY_CAMERAS[self.family]
        return layout(names, list(range(1, len(names) + 1)) if self.family == "eval" else None)

    def table_blueprint(self) -> rrb.Blueprint:
        """Card: the scene without video beside the first camera."""
        names: list[str] = FAMILY_CAMERAS[self.family]
        return blueprints.exoego_table_blueprint(scene_view(len(names), card=True), blueprints.camera_view(names[0], 1, 0))

    def table_fields(self) -> writing.TableFields:
        return writing.episode_table_fields("collection", "num_people", "body_source")
