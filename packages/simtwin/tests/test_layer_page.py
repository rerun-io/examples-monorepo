from dataclasses import replace
from pathlib import Path

from simtwin.blueprint import layout
from simtwin.page_gen import generate


def test_outputs(tmp_path: Path) -> None:
    layout().save("dataforge", tmp_path / "test.rbl")
    generate(tmp_path, True)
    assert "pending" in (tmp_path / "site/index.html").read_text()


def test_standins(tmp_path: Path) -> None:
    import rerun as rr

    from simtwin.rerun_layer import room

    path = tmp_path / "standins.rrd"
    rec = rr.RecordingStream("dataforge", recording_id="test")
    rec.save(path)
    room(rec, None)
    rec.flush()
    rec.disconnect()
    paths = {str(c.entity_path) for c in rr.chunk.RrdReader(path).stream() if c.is_static}
    assert "/world/simtwin/room/floor" in paths
    assert "/world/simtwin/colliders/bench" in paths


def test_final_page_has_no_unavailable_viewer(tmp_path: Path) -> None:
    generate(tmp_path, False)
    html = (tmp_path / "site/index.html").read_text()
    assert "Work in progress" not in html
    assert "embed.js" not in html


def test_page_media(tmp_path: Path) -> None:
    (tmp_path / "front.png").write_bytes(b"plate")
    generate(tmp_path, True, plates=tmp_path)
    html = (tmp_path / "site/index.html").read_text()
    assert 'class="rr-wip"' in html and "Now:" in html
    assert "Front · Capture" in html and "Front · Cycles" in html
    assert "rr-zoom" in html and "stylesheet" not in html


def test_optional_gallery_and_status(tmp_path: Path) -> None:
    from simtwin.apis.build_page import Config, main

    (tmp_path / "object_compare.png").write_bytes(b"comparison")
    main(Config(tmp_path, wip=True, now="Test <rim>", grasp_assisted="Median 2 cm"))
    html = (tmp_path / "site/index.html").read_text()
    assert "Object-by-Object Crop" in html
    assert "Test &lt;rim&gt;" in html
    assert "Median 2 cm" in html
    assert "free contact-only" in html
    assert "data-wip" in html


def test_complete_embed(tmp_path: Path) -> None:
    for name in ("web.rrd", "blueprint.rbl", "review.poster.jpg", "review.av1.mp4", "review.h264.mp4"):
        (tmp_path / name).write_bytes(b"test")
    generate(tmp_path, False)
    html = (tmp_path / "site/index.html").read_text()
    assert 'data-version="0.46.1-canonical-a720e99"' in html
    assert 'data-video="review"' in html
    assert (tmp_path / "site/review.h264.mp4").read_bytes() == b"test"


def test_visibility_metric(tmp_path: Path) -> None:
    from simtwin.apis.build_page import Config, main
    from simtwin.types import PersonEvalReport, save_json_record

    report = PersonEvalReport(
        "trial", "soma", 1, 3, 1, "", None, "", True, 1, 0.7, 0.8, {"front": 0.7}, {"front": 0.8}, 22.0, 17.0, 80.0, 90.0, 4.0, 10.0
    )
    save_json_record(report, tmp_path / "person_metrics.json")
    main(Config(tmp_path, visibility_filtered=True))
    html = (tmp_path / "site/index.html").read_text()
    assert "Visibility-filtered IoU excludes bin-occluded pixels for both" in html
    assert "<td>Front IoU</td><td>0.7</td><td>0.8</td>" in html
    assert "PersonEvalReport(" not in html


def test_three_mode_physics_and_concise_sharing(tmp_path: Path) -> None:
    from simtwin.apis.build_page import Config, main
    from simtwin.types import BinReplayReport, JointSweepResult, PhysicsReport, RoomSharingReport, save_json_record

    sharing = RoomSharingReport(
        total_local_episodes=286,
        same_rig_name_count=286,
        same_calib_seq_count=1,
        extrinsics_within_2cm_count=90,
        background_visually_similar_count=30,
        background_sampled_count=30,
        rig_name_counts={"sc_office_4exo_1": 286},
        calib_seq_counts={"cal_a": 1},
        camera_position_diff_median_m=0.0139,
        summary=(
            "77 calibrations. Kabsch centres plus +/-1 m axes, max centre residual <=2/5 cm [286, 286] of 286 (worst 12.98 mm). "
            "Median across episodes of four-view means [RGB MAE /255, median absolute Z cm] "
            "[[14.25, 13.027, 41.424, 38.546], [2.482, 1.037, 22.811, 17.288]]. 30/30 aligned RGB <20 and Z <5 cm. "
            "Stable geometry (median Z error <10 cm) ['floor', 'ceiling']. "
            "Possible displacement dates (details). {'office_chair_01': ['2026-03-10', '2026-03-12', '2026-03-13', '2026-03-17', '2026-03-18']}\n"
            + ("x" * 5000)
        ),
    )
    physics = PhysicsReport(
        episode_id="trial",
        scene_xml_path="scene.xml",
        replay_rrd_path="replay.rrd",
        mujoco_loaded=True,
        object_count=44,
        free_object_count=32,
        closed_solids_passed=True,
        initial_penetrating_pairs_before_qp=18,
        initial_penetrating_pairs_after_qp=0,
        notes="QP repair displacement: median 11.22 mm, max 77.53 mm across 17 moved free objects. All 32 free objects: median 0.00 mm, max 77.53 mm.",
        max_initial_penetration_mm=0.004,
        settling_duration_s=10.0,
        stable_free_objects=32,
        unstable_object_ids=(),
        joint_sweeps=(JointSweepResult("door_01", "door_01/hinge", True, True, 0.0),),
        bin_replay=BinReplayReport(
            1071,
            1071,
            1.4,
            0.45,
            28,
            True,
            804,
            11.5,
            0.65,
            0.71,
            1.27,
            0.01,
            105.7,
            105.8,
            True,
            "First 2 s mean 0.01 m.\nGrasp-assisted (contact-gated): active_frames=145, median_pos_err_m=0.71, final_pos_err_m=0.709, median_rot_err_deg=85.9, tipped=True, final_rot_err_deg=163.9",
        ),
    )
    from simtwin.page_gen import physics_results

    clean = replace(
        physics,
        initial_penetrating_pairs_before_qp=0,
        notes="QP repair displacement: median 0.00 mm, max 0.00 mm across 12 moved free objects.",
        bin_replay=replace(
            physics.bin_replay,
            notes=physics.bin_replay.notes
            + "\nWelded grip (force+torque-limited, rim contact): active_frames=232, final_pos_err_m=0.689, tipped=True",
        ),
    )
    results = physics_results(clean)
    assert "Not measured (authored specs arrived collision-free)" in results
    assert "12 moved" not in results
    assert "32 / 32 stable after repair (10 s gravity settling)" in results
    assert "Tracked-assisted weld (stabilized)" in results and "<td>0.689</td>" in results
    save_json_record(sharing, tmp_path / "room_sharing.json")
    save_json_record(physics, tmp_path / "physics_report.json")
    (tmp_path / "shots").mkdir()
    (tmp_path / "shots/shot-physics@10s.png").write_bytes(b"shot")
    (tmp_path / "room_sharing_proof.png").write_bytes(b"proof")
    main(Config(tmp_path, room_sharing_proof=tmp_path / "room_sharing_proof.png"))
    html = (tmp_path / "site/index.html").read_text()
    assert "Soft rim pull (force)" in html
    assert "145" in html
    assert "0.709" in html
    assert "worst 12.98 mm" in html
    assert "Opposite-view control: 41.424/255 RGB, 22.811 cm Z" in html
    assert "office_chair_01 (5/30 days)" in html
    assert "x" * 2000 not in html
    assert "<td>QP repair displacement</td><td>median 11.22 mm, max 77.53 mm" in html
    assert html.count("fail to follow the full drag") == 2
    assert "One shell for all days, furniture per day." in html
    assert "Unmodeled small clutter" in html
    assert html.index("03 / Dynamics") < html.index("shot-physics@10s.png") < html.index("04 / Limits")
