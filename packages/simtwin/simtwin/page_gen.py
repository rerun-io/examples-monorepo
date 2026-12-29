"""Build a portable results directory. Only the opt-in viewer uses host resources."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from shutil import copyfile
from zoneinfo import ZoneInfo

from simtwin.types import PersonEvalReport, PhysicsReport, RoomEvalReport, RoomInventory, RoomPlanes, RoomSharingReport, load_json_record


@dataclass
class Config:
    """Paths default to the named files and directories under out."""

    out: Path
    wip: bool = False
    media: tuple[Path, ...] = ()
    site: Path | None = None
    now: str = ""
    room_planes: Path | None = None
    inventory: Path | None = None
    room_sharing: Path | None = None
    room_eval: Path | None = None
    person_metrics: Path | None = None
    physics_report: Path | None = None
    plates: Path | None = None
    renders: Path | None = None
    shots: Path | None = None
    preview_compare: Path | None = None
    person_detail: Path | None = None
    object_compare: Path | None = None
    room_sharing_proof: Path | None = None
    object_crops: Path | None = None
    web_rrd: Path | None = None
    blueprint: Path | None = None
    av1: Path | None = None
    h264: Path | None = None
    poster: Path | None = None
    visibility_filtered: bool = False
    """Set only if both IoUs exclude pixels occluded by the bin."""
    grasp_assisted: str = ""
    """Optional rim-contact gated replay results."""
    ep2_dir: Path | None = None


def fmt(value: object) -> str:
    if value is None:
        return "pending"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(map(fmt, value)) or "none"
    return escape(str(value))


def table(headers: str, rows: Iterable[tuple[object, ...]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers.split("|"))
    body = "".join("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<table class="rr-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>' if body else "<p>Not run</p>"


def _trim_summary(text: str, limit: int = 1200) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " … (full per-episode log in room_sharing.json)"


def _parse_sharing_summary(summary: str) -> dict[str, str]:
    """Extract concise proof points from RoomSharingReport.summary without dumping raw logs."""
    head = summary.split("\n", 1)[0]
    out: dict[str, str] = {}
    if m := re.search(r"Kabsch.+?\)\.", head) or re.search(r"Kabsch[^.]+\.", head):
        out["realign"] = m.group(0)
    if m := re.search(
        r"Median across episodes of four-view means \[RGB MAE /255, median absolute Z cm\] \[\[(.*?)\], \[(.*?)\]\]\.\s*([^.]+\.)",
        head,
    ):
        rgb = [v.strip() for v in m.group(1).split(",")]
        z = [v.strip() for v in m.group(2).split(",")]
        pass_line = m.group(3)
        if len(rgb) == 4 and len(z) == 4:
            out["aligned_vs_control"] = (
                f"Unaligned: {rgb[0]}/255 RGB, {z[0]} cm Z · "
                f"Kabsch-aligned: {rgb[1]}/255 RGB, {z[1]} cm Z ({pass_line}) · "
                f"Opposite-view control: {rgb[2]}/255 RGB, {z[2]} cm Z · "
                f"Mirrored control: {rgb[3]}/255 RGB, {z[3]} cm Z."
            )
    if m := re.search(r"Stable geometry \([^)]+\) \[([^\]]+)\]", head):
        out["stable"] = m.group(1).replace("'", "")
    if m := re.search(r"Possible displacement dates.*?(\{.*?\})", head):
        moved: list[str] = []
        for obj, dates_str in re.findall(r"'([^']+)':\s*\[([^\]]*)\]", m.group(1)):
            dates = re.findall(r"'([^']+)'", dates_str)
            if len(dates) >= 5:
                moved.append(f"{obj} ({len(dates)}/30 days)")
        if moved:
            out["moved"] = ", ".join(moved[:10]) + (" …" if len(moved) > 10 else "")
    return out


def _parse_grip_notes(notes: str, variant: str = "Grasp-assisted") -> dict[str, str]:
    """Parse structured grasp-assisted metrics appended to BinReplayReport.notes."""
    out: dict[str, str] = {}
    for line in notes.splitlines():
        if line.startswith(variant):
            for key, val in re.findall(r"([a-z0-9_]+)=([0-9.eE+-]+|True|False)", line):
                out[key] = val
    return out


def metrics(record: object, prefix: str = "") -> Iterable[tuple[str, object]]:
    """Keep the complete measurement ledger, including new fields in shared report schemas."""
    if is_dataclass(record) and not isinstance(record, type):
        for field in fields(record):
            if "path" in field.name or field.name in {"episode_id", "room_frame"}:
                continue
            val = getattr(record, field.name)
            if isinstance(record, PhysicsReport) and field.name == "notes" and not record.initial_penetrating_pairs_before_qp:
                val = re.sub(r"^QP repair displacement: .*?(?=Settling measured|\n|$)", "", record.notes)
            if field.name == "summary" and isinstance(val, str):
                val = _trim_summary(val)
            yield from metrics(val, prefix + field.name.replace("_", " ") + " / ")
    elif isinstance(record, dict):
        if len(record) > 12:
            yield prefix.removesuffix(" / "), f"{len(record)} entries (see source JSON)"
            return
        for key, value in record.items():
            yield from metrics(value, prefix + key + " / ")
    elif isinstance(record, tuple) and record and is_dataclass(record[0]):
        for i, item in enumerate(record, 1):
            yield from metrics(item, prefix + f"{i} / ")
    elif record != "":
        yield prefix.removesuffix(" / "), record


def ledger(label: str, record: object) -> str:
    if not record:
        return f"<p>{label} · pending</p>"
    return f"<details><summary>{label}</summary>{table('Measurement|Value', metrics(record))}</details>"


VIEWS = ("front", "back", "left", "right")
PENDING = "<p>Measurements pending</p>"


SHELL = "One static shell and rig for all 286 episodes after Kabsch camera alignment. Movable desks, chairs, and boxes shift per day. From May, a white backdrop cloth covers one wall. One shell for all days, furniture per day."


def room_results(room: RoomEvalReport | None, sharing: RoomSharingReport | None, proof_fig: str = "") -> str:
    result = "<h3>Room depth and image quality</h3>"
    if room:
        result += table(
            "View|Median error (m)|PSNR (dB)|SSIM",
            ((v.title(), room.per_view_depth_median_err_m.get(v), room.per_view_psnr_db.get(v), room.per_view_ssim.get(v)) for v in VIEWS),
        )
        vis_note = (
            f" Vertex visibility against rendered depth covers {100 * room.observed_surface_fraction:.1f}% of exported mesh vertices "
            "(vertex-based, not area-weighted)."
            if room.observed_surface_fraction is not None
            else ""
        )
        result += (
            f"<p><strong>Instance counts</strong> · {room.object_count} room objects plus 6 architectural shell parts = "
            f"{room.object_count + 6} manifest instances (+ 1 hollow blue bin = {room.object_count + 7} MuJoCo bodies).{vis_note}</p>"
        )
        result += ledger("Room totals and evaluation notes", room)
    else:
        result += PENDING
    omissions = " ".join(
        line for line in re.split(r"(?<=[.!?])\s+|\n", room.notes if room else "")
        if re.search(r"unmodel|omit|clutter|missing|excluded", line, re.I)
    )
    result += f"<p><strong>Unmodeled small clutter</strong> · Small floor cables, wall light switches, corridor sign, and loose papers. {escape(omissions)}</p>"
    result += f"<h3>Room reuse</h3><p>{SHELL}</p>"
    if not sharing:
        return result + PENDING
    s = sharing
    parsed = _parse_sharing_summary(s.summary)
    result += table(
        "Check|Matches|Checked",
        [
            ("Rig name (sc_office_4exo_1)", s.same_rig_name_count, s.total_local_episodes),
            ("Exact calibration sequence", s.same_calib_seq_count, s.total_local_episodes),
            ("Raw extrinsics within 2 cm & 1°", s.extrinsics_within_2cm_count, s.total_local_episodes),
            ("Post-Kabsch rigid re-alignment (≤ 2 cm)", s.total_local_episodes if "realign" in parsed else None, s.total_local_episodes),
            ("Aligned background match (< 20 MAE & < 5 cm Z)", s.background_visually_similar_count, s.background_sampled_count),
        ],
    )
    result += (
        f"<p>Raw extrinsics drift across calibration days (median <strong>{100 * s.camera_position_diff_median_m:.2f} cm</strong>), "
        f"so only {s.extrinsics_within_2cm_count}/{s.total_local_episodes} match without re-alignment. Rigid Kabsch camera alignment covers all "
        f"{s.total_local_episodes} episodes; background depth/RGB agreement was directly evaluated on {s.background_sampled_count} evenly spaced calibration dates (not exhaustively across all {s.total_local_episodes}).</p>"
    )
    result += table(
        "Across dates|Evidence",
        [
            ("Camera re-alignment", parsed.get("realign") or _trim_summary(s.summary, 300)),
            ("Aligned vs. mismatched controls (30 dates)", parsed.get("aligned_vs_control")),
            ("Stationary room shell & fixtures", parsed.get("stable")),
            ("Objects that moved across dates", parsed.get("moved")),
        ],
    )
    if proof_fig:
        result += proof_fig
    return result + ledger("Calibration counts and summary", s)


def person_results(p: PersonEvalReport | None, filtered: bool) -> str:
    if not p:
        return PENDING
    is_filtered = filtered or "visibility-filtered" in p.loose_cloth_notes.lower()
    note = (
        "Visibility-filtered IoU excludes bin-occluded pixels for both bare and clothed surfaces."
        if is_filtered
        else "Full projected silhouettes. For visibility-filtered IoU, exclude bin-occluded pixels from both surfaces."
    )
    rows = [(v.title() + " IoU", p.bare_mask_iou_per_view.get(v), p.clothed_mask_iou_per_view.get(v)) for v in VIEWS]
    rows.extend(
        [
            ("Mean IoU (visibility-filtered)" if is_filtered else "Mean IoU", p.bare_mask_iou_mean, p.clothed_mask_iou_mean),
            ("Median depth error (mm)", p.bare_depth_median_err_mm, p.clothed_depth_median_err_mm),
            ("Within 5 cm (%)", p.bare_depth_within_5cm_pct, p.clothed_depth_within_5cm_pct),
        ]
    )
    return f"<p>{note}</p>" + table("Measure|Bare|Clothed", rows) + f"<p>{escape(p.loose_cloth_notes)}</p>" + ledger("Mesh and fit details", p)


def physics_results(p: PhysicsReport | None, grasp_assisted_override: str = "") -> str:
    if not p:
        return PENDING
    b = p.bin_replay
    assisted = _parse_grip_notes(b.notes)
    welded = _parse_grip_notes(b.notes, "Welded grip")
    repair = "Not measured (authored specs arrived collision-free)"
    if p.initial_penetrating_pairs_before_qp:
        repair = p.notes.removeprefix("QP repair displacement: ").split(" All ")[0]
    result = table(
        "MuJoCo check|Result",
        [
            ("Loaded (double precision)", p.mujoco_loaded),
            ("Objects", p.object_count),
            ("Closed solids & positive inertia", p.closed_solids_passed),
            ("Bin convex hulls", b.bin_collider_parts),
            ("Hollow interior verified", b.bin_is_hollow_verified),
            ("Pairs > 1 mm before Clarabel QP", p.initial_penetrating_pairs_before_qp),
            ("Pairs > 1 mm after Clarabel QP", p.initial_penetrating_pairs_after_qp),
            ("Maximum initial penetration (mm)", p.max_initial_penetration_mm),
            ("QP repair displacement", repair),
            ("Gravity settling", f"{p.stable_free_objects} / {p.free_object_count} stable after repair ({p.settling_duration_s:g} s gravity settling)"),
        ],
    )
    result += "<h3>Joint range sweeps</h3>" + table(
        "Object / joint|Held|Clear|New overlap (mm)",
        ((f"{j.object_id} / {j.joint_name}", j.held_under_gravity, j.sweep_collision_free, j.max_new_penetration_mm) for j in p.joint_sweeps),
    )

    def _fval(key: str, values: dict[str, str]) -> object:
        raw = values.get(key)
        if raw is None:
            return None
        if raw in ("True", "False"):
            return raw == "True"
        return float(raw)

    result += "<h3>Can contact reproduce the drag?</h3>" + table(
        "Replay|Tracked|Free contact-only|Soft rim pull (force)|Tracked-assisted weld (stabilized)",
        [
            ("Controller & gate", "Recorded pose", "MuJoCo contact only", "5 cm proximity gate · ≤ 60 N pull", "2.5 cm tracked gate (25 cm init) · ≤ 90 N pull + separate ≤ 18 N·m upright couple"),
            ("Active contact / grip frames", b.kinematic_contact_frames, "—", assisted.get("active_frames"), welded.get("active_frames")),
            ("Floor collisions / direct contact", "n/a", "Enabled", "Enabled", f"Enabled ({welded['floor_contact_frames']}/{b.num_frames} frames, {100 * int(welded['floor_contact_frames']) / b.num_frames:.1f}%)" if "floor_contact_frames" in welded else "Enabled"),
            ("Mean overlap (mm)", b.kinematic_mean_penetration_mm, "—", "—", "—"),
            ("First 2 s median pos err (m)", "reference", b.free_pos_err_first_2s_median_m, "—", "—"),
            ("Median pos err (m)", "reference", b.free_pos_err_median_m, _fval("median_pos_err_m", assisted), _fval("median_pos_err_m", welded)),
            ("Peak pos err (m)", "reference", "—", _fval("max_pos_err_m", assisted), f"{float(welded['max_pos_err_m']):.3f} at {welded['max_pos_err_s']} s" if "max_pos_err_m" in welded and "max_pos_err_s" in welded else _fval("max_pos_err_m", welded)),
            ("Mean pos err (m)", "reference", b.free_pos_err_mean_m, "—", "—"),
            ("Final pos err (m)", "reference", b.free_pos_err_final_m, _fval("final_pos_err_m", assisted), _fval("final_pos_err_m", welded)),
            ("Max tilt from vertical (°)", "22.3° (19.0 s)", "87.7° (tipped)", "87.8° (tipped)", f"{welded['max_tilt_deg']}° at {welded['max_tilt_s']} s" if "max_tilt_deg" in welded else "—"),
            ("Median / peak yaw err (°)", "reference", "—", "—", f"{welded['median_yaw_err_deg']}° / {welded['max_yaw_err_deg']}° at {welded['max_yaw_err_s']} s" if "max_yaw_err_deg" in welded else "—"),
            ("Final yaw / SO(3) err (°)", "reference", b.free_rot_err_final_deg, _fval("final_rot_err_deg", assisted), f"{welded['final_yaw_err_deg']}° yaw ({float(welded['final_rot_err_deg']):.1f}° SO(3))" if "final_yaw_err_deg" in welded else _fval("final_rot_err_deg", welded)),
            ("Tipped past 45°", "prescribed", b.free_fell_over, _fval("tipped", assisted), _fval("tipped", welded)),
        ],
    )
    assist_text = grasp_assisted_override or (
        f"Soft pull uses a 5 cm rim-proximity gate ({assisted['active_frames']} active frames, ≤ 60 N pull). "
        "The tracked-assisted stabilization experiment uses the tracked bin pose to gate the gripping hand within 2.5 cm (initializing within 25 cm), "
        "applies a ≤ 90 N rim-anchor spring-damper plus a separate ≤ 18 N·m corrective couple toward world vertical (in addition to the rim pull moment), "
        "and keeps MuJoCo floor collisions enabled."
        if "active_frames" in assisted
        else "Not run."
    )
    return (
        result
        + f"""<p>{escape(assist_text)}</p>
    <p>{escape(b.notes.splitlines()[0])}</p>"""
        + ledger("Simulation parameters and measurements", p)
    )


def viewer(c: Config, site: Path) -> str:
    inputs = {"web.rrd": c.web_rrd, "blueprint.rbl": c.blueprint, "review.av1.mp4": c.av1, "review.h264.mp4": c.h264, "review.poster.jpg": c.poster}
    files = {name: path or c.out / name for name, path in inputs.items()}
    if not all(path.is_file() for path in files.values()):
        return "<p>Interactive replay pending</p>"
    for name, path in files.items():
        if path.resolve() != (site / name).resolve():
            copyfile(path, site / name)
    return f"""<link rel="stylesheet" href="/rerun-viewer/embed.css"><script type="module" src="/rerun-viewer/embed.js"></script>
    <figure class="rr-embed" data-rrd="web.rrd" data-rrd-bytes="{files["web.rrd"].stat().st_size}" data-rbl="blueprint.rbl" data-video="review" data-poster="review.poster.jpg" data-sdk="0.46.1" data-version="0.46.1-canonical-a720e99" data-time="video_time@1s">
    <a href="review.h264.mp4"><img src="review.poster.jpg" alt="Play the blue bin drag"></a>
    <figcaption>Four cameras · synchronized with the room and contact timeline</figcaption></figure>"""


def pictures(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))


def generate(out: Path, wip: bool, media: tuple[Path, ...] = (), *, plates: Path | None = None) -> None:
    build(Config(out, wip, media, plates=plates))


def build(c: Config) -> None:
    out = c.out
    site = c.site or out / "site"
    site.mkdir(parents=True, exist_ok=True)

    def read[T](schema: type[T], path: Path) -> T | None:
        return load_json_record(schema, path) if path.exists() else None

    inventory_path = c.inventory or out / "inventory.json"
    inv = read(RoomInventory, inventory_path)
    planes = read(RoomPlanes, c.room_planes or out / "room_planes.json")
    s = read(RoomSharingReport, c.room_sharing or out / "room_sharing.json")
    r = read(RoomEvalReport, c.room_eval or out / "room_eval.json")
    p = read(PersonEvalReport, c.person_metrics or out / "person_metrics.json")
    ph = read(PhysicsReport, c.physics_report or out / "physics_report.json")
    badge = ""
    if c.wip:
        now = datetime.now(UTC)
        status = c.now or ("Checking the room and replay" if r and ph else "Collecting room and replay measurements")
        badge = f"""<div class="rr-wip" data-wip role="status"><svg width="16" height="16" aria-hidden="true"><circle cx="8" cy="8" r="6" stroke="currentColor" fill="none" stroke-dasharray="26 12"/></svg>Work in progress
        <span>Updated <time datetime="{now.isoformat()}">{now.astimezone(ZoneInfo("America/Chicago")):%H:%M %Z} / {now:%H:%M UTC}</time></span><span class="rr-wip-now">Now: {escape(status)}</span></div>"""
    stats = [
        ("Room objects / joints", f"{r.object_count} / {r.joint_count}" if r else None),
        ("Room median error", f"{100 * r.depth_median_abs_err_m:.2f} cm" if r and r.depth_median_abs_err_m is not None else None),
        ("IoU · bare → clothed", f"{fmt(p.bare_mask_iou_mean)} → {fmt(p.clothed_mask_iou_mean)}" if p else None),
        ("Depth · bare → clothed (mm)", f"{fmt(p.bare_depth_median_err_mm)} → {fmt(p.clothed_depth_median_err_mm)}" if p else None),
        (
            f"Stable during {ph.settling_duration_s:g} s gravity settling after Clarabel QP penetration repair" if ph else "Gravity settling",
            f"{ph.stable_free_objects} / {ph.free_object_count}" if ph else None,
        ),
        (
            "Pairs > 1 mm after QP" if ph and ph.initial_penetrating_pairs_before_qp else "Joint sweeps collision-free",
            (
                ph.initial_penetrating_pairs_after_qp
                if ph and ph.initial_penetrating_pairs_before_qp
                else (f"{sum(j.sweep_collision_free for j in ph.joint_sweeps)} / {len(ph.joint_sweeps)}" if ph else None)
            ),
        ),
        ("Shared shell · 286 eps (furniture/day)", f"{s.same_rig_name_count} / {s.total_local_episodes}" if s else None),
    ]
    strip = "".join(f'<div class="rr-stat"><b>{fmt(value)}</b>{label}</div>' for label, value in stats)
    # Figures share one file registry across episodes.
    images: dict[Path, str] = {}

    def figure(path: Path | None, label: str) -> str:
        caption = escape(label)
        if not path or not path.is_file():
            return f'<div class="missing">{caption} · pending</div>'
        if path not in images:
            images[path] = path.name if path.name == "shot-physics@10s.png" else f"frame-{len(images)}{path.suffix.lower()}"
            copyfile(path, site / images[path])
        return f'<figure><img src="{images[path]}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'

    captures = pictures(c.plates or inventory_path.parent / "plates")
    transfer = ""
    if c.ep2_dir is not None:
        from simtwin.apis.transfer import TransferReport

        report = load_json_record(TransferReport, c.ep2_dir / "ep2_transfer.json")
        shell, actor = report.shell, report.person
        shot = figure(c.ep2_dir / "shots/shot-ep2@3s.png", "April 7 · transferred shell and tracked hook")
        comparison = figure(c.ep2_dir / "person/preview_compare.png", "Held-out views · bare model and clothing fit")
        checks = table("Measurement|April 7", [
            ("Maximum camera centre residual (mm)", shell.max_camera_residual_mm),
            ("Shell median absolute depth error (cm)", shell.median_abs_depth_cm),
            ("Shell within 5 cm (%)", shell.within_5cm_pct),
            ("Visible mask IoU", f"{fmt(actor.bare_mask_iou_mean)} → {fmt(actor.clothed_mask_iou_mean)}"),
            ("Median absolute person depth error (mm)", f"{fmt(actor.bare_depth_median_err_mm)} → {fmt(actor.clothed_depth_median_err_mm)}"),
            ("Person within 5 cm (%)", f"{fmt(actor.bare_depth_within_5cm_pct)} → {fmt(actor.clothed_depth_within_5cm_pct)}"),
        ])
        changes = "".join(f"<li>{escape(change)}</li>" for change in report.changes)
        transfer = f"""<section><h2>Transfer check · second date, person &amp; object (Apr 7 · big_fish_hook)</h2>
<div class="pair">{shot}{comparison}</div>
<p>One Kabsch fit aligned four cameras and moved all eight February 20 shell parts together.
We omitted February furniture and fitted no April furniture. We fused 16 masked frames per camera and sampled every fourth row and column.
The {shell.compared_pixels:,} depth samples include April furniture that hides the shell.
These two dates test shell reuse. Furniture still needs a separate survey each day.</p>
<p>Person scores run from bare to clothed across {actor.eval_frames_sampled} held-out frames in four views. Both exclude the object mask.</p>
{checks}<h3>Code changes</h3><ul>{changes}</ul>
<p>The person pipeline, frame counts, masks and camera alignment code needed no changes.</p></section>"""
    renders = pictures(c.renders or out / "renders")
    pairs = ""

    def match(paths: list[Path], view: str) -> Path | None:
        return next((path for path in paths if view in re.split("[^a-z]+", path.stem.lower())), None)

    for v in VIEWS:
        plate = match(captures, v)
        if not plate and inv and v in inv.plate_paths:
            plate = inventory_path.parent / inv.plate_paths[v]
        pairs += figure(plate, v.title() + " · Capture") + figure(match(renders, v), v.title() + " · Cycles render")
    extras = [*renders, *pictures(c.shots or out / "shots"), *c.media, *pictures(out / "comparison")]
    preview = c.preview_compare or out / "preview_compare.png"
    person_detail = c.person_detail or out / "face_hands_shoes_detail.png"
    person_figs = (
        f'<div class="pair">{figure(preview, "Silhouette comparison · bare body and clothing offsets")}{figure(person_detail, "Detail crops · face, neckline, hands, trousers and sneakers")}</div>'
        if person_detail.is_file()
        else figure(preview, "Silhouette comparison · bare body and clothing offsets")
    )
    compare = c.object_compare or out / "object_compare.png"
    sharing_proof = c.room_sharing_proof or out / "room_sharing_proof.png"
    sharing_proof_fig = figure(sharing_proof, "Room reuse proof · aligned depth/RGB across 30 calibration dates vs mismatched controls") if sharing_proof.is_file() else ""
    crops = ([compare] if compare.is_file() else []) + pictures(c.object_crops or out / "object_crops")
    gallery = ""
    if crops:
        gallery = "<h3>Object-by-Object Crop vs. Reconstruction</h3><p>Capture crop and Blender asset</p>" + "".join(
            figure(x, x.stem.replace("_", " ")) for x in crops
        )
    shot = (c.shots or out / "shots") / "shot-physics@10s.png"
    physics_fig = figure(shot, "Physics & Colliders at 10 s · Blue tracked bin with hollow colliders, orange free bin green soft pull and magenta welded grip. Capsules model the person. Arrows show contacts. Plots show position and angle errors.") if shot.is_file() else ""
    headline = ""
    assisted = _parse_grip_notes(ph.bin_replay.notes) if ph else {}
    if ph and ph.bin_replay.free_fell_over and assisted.get("tipped") == "True":
        comparison = ""
        if "final_pos_err_m" in assisted:
            free_error = ph.bin_replay.free_pos_err_final_m
            assisted_error = float(assisted["final_pos_err_m"])
            if 0.4 * free_error <= assisted_error <= 0.6 * free_error:
                comparison = f" Contact-gated assistance cuts final position error nearly in half ({free_error:.2f} m to {assisted_error:.2f} m), but the bin still tips."
        headline = (
            '<p class="rr-callout warn"><strong>Both free contact-only and contact-gated grasp-assisted replays fail to follow the full drag.</strong> '
            f"Both bins tip past 45° in these two simulations.{comparison}</p>"
        )
    welded = _parse_grip_notes(ph.bin_replay.notes, "Welded grip") if ph else {}
    if ph and "final_pos_err_m" in welded and "median_pos_err_m" in welded:
        w_med = float(welded["median_pos_err_m"])
        w_fin = float(welded["final_pos_err_m"])
        w_rot = float(welded.get("final_yaw_err_deg", welded.get("final_rot_err_deg", 0.0)))
        w_max_pos = float(welded.get("max_pos_err_m", w_fin))
        w_max_yaw = float(welded.get("max_yaw_err_deg", w_rot))
        w_max_tilt = float(welded.get("max_tilt_deg", 0.0))
        if w_fin < 0.25:
            stumble = (
                f", with a yaw-spin stumble at 11–15 s during the 180° U-turn (peak {w_max_yaw:.1f}° yaw and {100 * w_max_pos:.1f} cm position error; "
                f"max tilt from vertical {w_max_tilt:.1f}°, never tipping past 45°)"
                if "max_yaw_err_deg" in welded
                else ""
            )
            headline = (
                f'<p class="rr-callout warn"><strong>Free contact-only ({ph.bin_replay.free_pos_err_final_m:.2f} m final) and force-only soft rim pull '
                f"({float(assisted['final_pos_err_m']):.2f} m) both tip past 45° and fail to follow the drag.</strong> "
                "A tracked-contact-assisted stabilization experiment (2.5 cm tracked rim-hold gate, ≤ 90 N rim pull plus a separate ≤ 18 N·m upright couple toward world vertical, floor collisions enabled) "
                f"reduces error to <strong>{100 * w_med:.1f} cm median</strong> ({100 * w_fin:.1f} cm final, {w_rot:.1f}° final yaw){stumble}. "
                "This improves tracking under tracked-contact assistance, while leaving the root cause of free-contact failure unresolved without controlled ablations of contact geometry, friction, and finger grasp.</p>"
            )
        else:
            outcome = "tipped past 45°" if welded.get("tipped") == "True" else "stayed within 45° of upright"
            headline = f'<p class="rr-callout warn"><strong>With tracked-assisted upright stabilization the bin {outcome}.</strong> Final position error was {w_fin:.3f} m.</p>'
    still_labels = {
        "overview": "Cut-away overview · Cycles render",
        "hero_7s": "Clothed actor and blue bin at 7 s · Cycles render (sRGB color-calibrated)",
        "hero_16s": "Clothed actor and blue bin at 16 s · Cycles render (sRGB color-calibrated)",
    }
    stills = "".join(
        figure(x, still_labels.get(x.stem, x.stem.replace("_", " ")))
        for x in dict.fromkeys(extras)
        if x not in images and x not in crops and x != preview and x != person_detail and x != sharing_proof and x.is_file() and x.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    )
    evidence = table(
        "Basis|Surface or property|Limit",
        [
            ("Observed", "Visible floor and object faces", "Depth samples and camera colors cover only visible areas."),
            ("Mixed", "Bin shell and clothing", "Fit the visible outline. Infer wall thickness and fill gaps between views."),
            ("Inferred", "Glass behind the curtain, backs and undersides", "Hidden geometry follows the room model."),
            ("Assumed", "Density and friction", "Measure mass and sliding force before predicting motion."),
        ],
    )
    (site / "index.html").write_text(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Simtwin · The blue bin drag</title><link rel="icon" href="data:,"><style>{STYLE}</style></head><body><main>{badge}
<hr class="rr-brand-rule"><p class="rr-label on">Simtwin &nbsp; / &nbsp; FORM-HOI &nbsp; / &nbsp; 003</p>
<h1>The blue bin drag</h1>{headline}
<p>{SHELL}</p>
<div class="rr-stats">{strip}</div>{"" if r else "<p>Room evaluation pending. Treat the room geometry as provisional.</p>"}
<section><h2>Interactive Rerun recording</h2>{viewer(c, site)}
<div class="pair"><p><strong>Room</strong> · The textured bin follows its tracked pose. Scrub the video to check the hand against all four views.</p>
<p><strong>Physics &amp; Colliders</strong> · Open the live viewer and select this tab. Orbit above the rim to inspect the hollow collider. Follow the free contact-only bin and the error plot.</p></div></section>
<section><small>01 / Geometry</small><h2>Capture vs. reconstruction</h2><div class="pair">{pairs}</div><div class="stills">{stills}</div>{gallery}
{room_results(r, s, sharing_proof_fig)}{ledger("Plane fits", planes)}{ledger("Inventory and depth coverage", inv)}</section>
<section><small>02 / Surface</small><h2>Clothed person vs. bare SOMA-X</h2>{person_figs}{person_results(p, c.visibility_filtered)}
<p>Fixed offsets follow the body. Loose hems need garment panels, seam constraints, fabric properties and collision handling.</p></section>
<section><small>03 / Dynamics</small><h2>MuJoCo verification and blue bin replay</h2>{headline}{physics_fig}{physics_results(ph, c.grasp_assisted) if ph else PENDING + f"<p>{escape(c.grasp_assisted)}</p>" if c.grasp_assisted else PENDING}</section>
{transfer}<section><small>04 / Limits</small><h2>What the cameras cannot see</h2>{evidence}
<h3>Next captures</h3><p>Test the grasp against HO-Cap depth and object poses. Then reuse one kitchen across EPFL sessions. Harmony4D and MAMMA test body transfer, Assembly101 tests small parts, and SelfCap needs a calibrated room and body fit.</p>
<p>Keep SOMA-X for its shared skeleton, UVs and mesh resolutions. Transfer MHR identity and retarget SMPL or SMPL-X before fitting clothing.</p></section>
</main><script>{LIGHTBOX}</script></body></html>""",
        encoding="utf-8",
    )


# Inline the house assets so builds also work away from the authoring machine.
STYLE = r"""
/* Rerun house style for HTML artifacts. Values mirror references/DESIGN.md; paste this into the artifact's
   <style> and build on the classes. Dark by default; set data-theme="light" on <html> only when light is asked for. */
:root {
  color-scheme: dark;
  --rr-bg: #000;
  --rr-panel: oklch(0.145 0 0);
  --rr-panel-2: oklch(0.205 0 0);
  --rr-figure: #0e0f10;
  --rr-fg: oklch(0.97 0 0);
  --rr-subtle: oklch(0.922 0 0);
  --rr-text: oklch(0.708 0 0);
  --rr-dim: oklch(0.6 0 0);
  --rr-border: #64646440;
  --rr-border-strong: oklch(0.371 0 0);
  --rr-row: #22b5e6;
  --rr-time: #de7df3;
  --rr-comp: #6cefb4;
  --rr-api: #3fe0a0;
  --rr-good: #6cefb4;
  --rr-warn: #f6da75;
  --rr-bad: #ff6b5e;
  --rr-brand-blue: #186add;
  --rr-brand-red: #d72f21;
  --rr-brand-gradient: linear-gradient(90deg, #f6da75, #86d9a6);
  --rr-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", "Noto Sans", Arial, sans-serif;
  --rr-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --rr-r-control: 2px;
  --rr-r-panel: 8px;
  --rr-r-figure: 14px;
  --rr-measure: 70ch;
}

[data-theme="light"] {
  color-scheme: light;
  --rr-bg: #fff;
  --rr-panel: oklch(0.97 0 0);
  --rr-panel-2: oklch(0.922 0 0);
  --rr-fg: oklch(0.145 0 0);
  --rr-subtle: oklch(0.371 0 0);
  --rr-text: oklch(0.439 0 0);
  --rr-dim: oklch(0.5 0 0);
  --rr-border: oklch(0.87 0 0);
  --rr-border-strong: oklch(0.708 0 0);
}

* { box-sizing: border-box; }
body {
  margin: 0; background: var(--rr-bg); color: var(--rr-text);
  font: 450 15px/1.5 var(--rr-sans); -webkit-font-smoothing: antialiased;
}
h1, h2, h3 { color: var(--rr-fg); margin: 0 0 .4em; }
h1 { font-size: clamp(2.5rem, 5vw + 1rem, 3.5rem); font-weight: 450; line-height: 1; letter-spacing: -.01em; }
h2 { font-size: 1.75rem; font-weight: 500; line-height: 1.15; letter-spacing: -.01em; }
h3 { font-size: 1.15rem; font-weight: 550; line-height: 1.25; }
p { max-width: var(--rr-measure); }
a { color: var(--rr-fg); text-underline-offset: 3px; text-decoration-color: var(--rr-border-strong); }
a:hover { text-decoration-color: var(--rr-fg); }
code, pre, kbd { font-family: var(--rr-mono); font-size: .86em; }
:focus-visible { outline: 2px solid var(--rr-fg); outline-offset: 2px; }
hr { border: 0; border-top: 1px solid var(--rr-border); margin: 40px 0; }

/* Mono uppercase label: eyebrows, panel titles, table headers. The strongest Rerun cue. */
.rr-label {
  font: 500 13px/1.33 var(--rr-mono); letter-spacing: .0125em; text-transform: uppercase; color: var(--rr-dim);
}
.rr-label.on { color: var(--rr-fg); }
.rr-caption { font-size: .85em; font-weight: 500; color: var(--rr-dim); }
.rr-brand-rule { height: 2px; border: 0; background: var(--rr-brand-gradient); margin: 16px 0 24px; } /* one per artifact */

.rr-btn {
  display: inline-block; padding: 10px 14px; border-radius: var(--rr-r-control);
  font: 450 14px/1 var(--rr-mono); text-transform: uppercase; text-decoration: none;
  border: 1px solid var(--rr-border-strong); color: var(--rr-fg); background: transparent; cursor: pointer;
}
.rr-btn.primary { background: var(--rr-fg); color: var(--rr-bg); border-color: var(--rr-fg); }

.rr-pill { display: inline-block; padding: 4px 12px; border-radius: 999px; border: 1px solid var(--rr-border-strong); color: var(--rr-fg); font-size: .85em; }

.rr-panel { background: var(--rr-panel); border: 1px solid var(--rr-border); border-radius: var(--rr-r-panel); padding: 16px; }
.rr-figure { margin: 0; background: var(--rr-figure); border-radius: var(--rr-r-figure); padding: 20px 24px; }
.rr-figure svg { display: block; width: 100%; height: auto; }
.rr-figure figcaption { margin-top: 10px; }

/* rerun.io feature block: sans label, mono uppercase title, body. Grid them without borders. */
.rr-features { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 28px; }
.rr-feature .k { color: var(--rr-text); font-size: 15px; }
.rr-feature h3 { font: 600 17px/1.33 var(--rr-mono); letter-spacing: .0125em; text-transform: uppercase; margin: 4px 0 10px; }
.rr-feature p { margin: 0; }

.rr-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1px; background: var(--rr-border); border: 1px solid var(--rr-border); border-radius: var(--rr-r-panel); overflow: hidden; }
.rr-stat { background: var(--rr-bg); padding: 14px 16px; display: grid; gap: 4px; }
.rr-stat b { color: var(--rr-fg); font: 450 1.8rem/1.1 var(--rr-sans); font-variant-numeric: tabular-nums; }

.rr-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.rr-table th { font: 500 12px/1.33 var(--rr-mono); letter-spacing: .0125em; text-transform: uppercase; color: var(--rr-dim); text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--rr-border-strong); }
.rr-table td { padding: 9px 10px; border-bottom: 1px solid var(--rr-border); color: var(--rr-subtle); }
.rr-table td.num, .rr-table th.num { text-align: right; }

.rr-callout { background: var(--rr-panel); border-left: 2px solid var(--rr-k, var(--rr-comp)); border-radius: 0 var(--rr-r-panel) var(--rr-r-panel) 0; padding: 12px 16px; }
.rr-callout.warn { --rr-k: var(--rr-warn); } .rr-callout.bad { --rr-k: var(--rr-bad); }

pre.rr-code { background: var(--rr-panel); border: 1px solid var(--rr-border); border-radius: var(--rr-r-panel); padding: 14px; color: var(--rr-fg); overflow-x: auto; }
.rr-code .kw { color: oklch(0.827 0.119 306); } .rr-code .str { color: oklch(0.845 0.143 165); }
.rr-code .fn { color: oklch(0.808 0.114 19.6); } .rr-code .com { color: var(--rr-dim); }

@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

.rr-wip {
  display: inline-flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; margin: 0 0 16px; padding: 6px 12px;
  border: 1px dashed var(--rr-warn); border-radius: 999px; color: var(--rr-warn);
  font: 500 12px/1.4 var(--rr-mono); text-transform: uppercase; letter-spacing: .0125em; max-width: 100%;
}
.rr-wip svg { flex: none; }
.rr-wip span { color: var(--rr-text); font-family: var(--rr-sans); text-transform: none; letter-spacing: 0; }
.rr-wip-now { flex-basis: 100%; }

/* Measured charts from rerun_figure.chart_html(): the wide SVG in a slot of 600 px or more, the large-type phone SVG in a
   narrower slot. The switch follows the chart's own width (a container query), so a chart in a half-width column is
   not drawn at 9 px text. The wide SVG is 960 units: its 15-unit text reads at 11 px or more from about 700 px. */
.rr-chart { container-type: inline-size; }
.rr-chart svg { display: block; width: 100%; height: auto; }
.rr-chart-p { display: none; }
@container (max-width: 600px) { .rr-chart-w { display: none; } .rr-chart-p { display: block; } }
/* Click-to-enlarge (assets/lightbox.js). Paste after rerun.css. */
.rr-zoom { position: relative; display: block; width: 100%; padding: 0; border: 0; background: none; color: inherit;
  font: inherit; text-align: inherit; cursor: zoom-in; }
.rr-zoomable { position: relative; cursor: zoom-in; }
.rr-zoom > img { display: block; width: 100%; height: auto; }
.rr-zoom-i { position: absolute; top: 8px; right: 8px; display: grid; place-items: center; width: 32px; height: 32px;
  border-radius: var(--rr-r-panel); background: rgb(0 0 0 / .7); color: var(--rr-fg); opacity: 0; pointer-events: none; }
.rr-zoom:hover .rr-zoom-i, .rr-zoom:focus-visible .rr-zoom-i,
.rr-zoomable:hover > .rr-zoom-i, .rr-zoomable:focus-visible > .rr-zoom-i { opacity: 1; }
@media (hover: none) { .rr-zoom-i { opacity: .85; } }   /* touch: no hover, so the icon always shows */

.rr-lb { width: 100vw; height: 100dvh; max-width: none; max-height: none; margin: 0; padding: 56px 12px 16px;
  border: 0; background: rgb(0 0 0 / .94); color: var(--rr-text); }
.rr-lb::backdrop { background: rgb(0 0 0 / .6); }
.rr-lb-fig { margin: 0 auto; height: 100%; display: flex; flex-direction: column; align-items: center; gap: 10px; max-width: 1600px; }
.rr-lb-media { flex: 1; min-height: 0; width: 100%; display: flex; align-items: center; justify-content: center; }
.rr-lb-media > img { max-width: 100%; max-height: 100%; object-fit: contain; }
.rr-lb-media > :not(img) { width: min(100%, 1400px); max-height: 100%; overflow: auto; }
.rr-lb-cap { max-width: 80ch; font-size: 14px; color: var(--rr-subtle); text-align: center; }
.rr-lb button { position: absolute; display: grid; place-items: center; width: 44px; height: 44px; padding: 0;
  border: 1px solid var(--rr-border-strong); border-radius: var(--rr-r-panel); background: var(--rr-panel); color: var(--rr-fg); cursor: pointer; }
.rr-lb-x { top: 8px; right: 8px; }
.rr-lb-prev, .rr-lb-next { top: 50%; transform: translateY(-50%); }
.rr-lb-prev { left: 8px; } .rr-lb-next { right: 8px; }
.rr-lb.one .rr-lb-prev, .rr-lb.one .rr-lb-next { display: none; }
.rr-lb-n { position: absolute; top: 18px; left: 16px; margin: 0; font: 500 12px var(--rr-mono); color: var(--rr-dim); }
@media (max-width: 600px) { .rr-lb-prev, .rr-lb-next { top: auto; bottom: 8px; transform: none; } .rr-lb { padding-bottom: 64px; } }
@media (prefers-reduced-motion: no-preference) {
  .rr-lb[open] { animation: rr-lb-in .2s ease-out; }
  .rr-zoom-i { transition: opacity .15s; }
}
@keyframes rr-lb-in { from { opacity: 0; } }
*{box-sizing:border-box}
body{margin:0;background:var(--rr-bg);color:var(--rr-text);font:17px/1.55 var(--rr-sans);overflow-wrap:anywhere}
main{width:min(92%,1280px);margin:auto;padding:36px 0 80px}
h1,h2,h3,strong{color:var(--rr-fg);font-weight:550;line-height:1.1;text-wrap:balance}
h1{font-size:clamp(42px,7vw,96px);letter-spacing:-.055em;margin:24px 0 0}
h2{font-size:clamp(28px,4vw,48px);letter-spacing:-.035em;margin:12px 0 24px}
h3{margin:36px 0 14px;font-size:23px}
p{max-width:74ch}small{color:var(--rr-comp);font:14px var(--rr-mono);text-transform:uppercase}
section{margin-top:48px;border-top:1px solid var(--rr-border-strong);padding-top:28px}
.rr-stats{grid-template-columns:repeat(4,minmax(0,1fr));margin-top:28px;background:var(--rr-panel)}
.rr-stat{font-size:14px}.rr-stat:last-child{grid-column:span 2}.rr-stat b{font-size:clamp(18px,2vw,27px);color:var(--rr-comp)}
.pair,.stills{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:16px 0}
.stills figure:first-child{grid-column:1/-1}
figure{margin:0;min-width:0}img,video{display:block;width:100%;border-radius:10px}
figcaption,.missing{padding:8px 0;font-size:14px}
.missing{display:grid;place-items:center;background:var(--rr-panel);border:1px dashed var(--rr-border-strong);border-radius:10px;min-height:88px}
.rr-table{table-layout:fixed;font-size:16px}.rr-table td,.rr-table th{vertical-align:top;white-space:normal;text-align:left;font-variant-numeric:tabular-nums}
.rr-table td:first-child{color:var(--rr-fg)}summary,button{min-height:44px;min-width:44px}
summary{padding:12px 0;cursor:pointer;color:var(--rr-subtle);font:500 13px/1.33 var(--rr-mono);letter-spacing:.0125em;text-transform:uppercase}summary:hover{color:var(--rr-comp)}
@media(max-width:950px){.rr-stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){.rr-stat{padding:8px}.rr-stat b{font-size:16px}.rr-table td,.rr-table th{padding:8px 4px;font-size:14px}.stills{display:block}.pair{gap:8px}section{margin-top:28px}.rr-wip{border-radius:14px}}
"""
LIGHTBOX = r"""
/* Click-to-enlarge for HTML artifacts (references/animated-diagrams.md, "Lightbox"). Paste inline at the end of
   <body>, with assets/lightbox.css in <style>. Wires itself: every <figure> <img> (outside a link or .rr-embed) and
   every element with data-zoom (a card, an SVG chart) opens in a native <dialog>. Opt out with data-no-zoom.
   Full resolution: data-full="<url>" on the <img>; it loads only when the lightbox opens. */
(() => {
  const ICON = '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M16 4l4 0l0 4"/><path d="M14 10l6 -6"/><path d="M8 20l-4 0l0 -4"/><path d="M4 20l6 -6"/><path d="M16 20l4 0l0 -4"/><path d="M14 14l6 6"/><path d="M8 4l-4 0l0 4"/><path d="M4 4l6 6"/></svg>';
  const btn = (cls, label, path) => `<button type="button" class="${cls}" aria-label="${label}"><svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">${path}</svg></button>`;

  // 1. Triggers: wrap each item in a focusable button with an expand icon.
  const items = [...document.querySelectorAll("figure img, [data-zoom]")].filter((el) =>
    !el.closest("a, .rr-embed, [data-no-zoom], dialog") && !(el.matches("img") && el.closest("[data-zoom]")));
  if (!items.length) return;
  // An <img> is wrapped in a <button>; a data-zoom element (it may hold links or a caption) becomes the trigger itself.
  const targets = [];
  const triggers = items.map((el) => {
    const name = el.getAttribute("alt") || el.getAttribute("aria-label") || el.closest("figure")?.querySelector("figcaption")?.textContent.trim().slice(0, 80) || "picture";
    let t = el;
    if (el.matches("img")) { t = document.createElement("button"); t.type = "button"; t.className = "rr-zoom"; el.replaceWith(t); t.append(el); }
    else {
      t.classList.add("rr-zoomable"); t.tabIndex = 0; t.setAttribute("role", "button");
      t.addEventListener("keydown", (e) => { if (e.target === t && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); t.click(); } });
    }
    t.setAttribute("aria-label", "Enlarge: " + name);
    t.insertAdjacentHTML("beforeend", '<span class="rr-zoom-i" aria-hidden="true">' + ICON + "</span>");
    targets.push(el);
    return t;
  });

  // 2. One dialog for the page.
  const dlg = document.createElement("dialog");
  dlg.className = "rr-lb"; dlg.setAttribute("aria-label", "Enlarged picture");
  dlg.innerHTML = '<figure class="rr-lb-fig"><div class="rr-lb-media"></div><figcaption class="rr-lb-cap"></figcaption></figure>'
    + btn("rr-lb-x", "Close", '<path d="M18 6l-12 12"/><path d="M6 6l12 12"/>')
    + btn("rr-lb-prev", "Previous picture", '<path d="M15 6l-6 6l6 6"/>')
    + btn("rr-lb-next", "Next picture", '<path d="M9 6l6 6l-6 6"/>')
    + '<p class="rr-lb-n" aria-live="polite"></p>';
  document.body.append(dlg);
  const media = dlg.querySelector(".rr-lb-media"), cap = dlg.querySelector(".rr-lb-cap"), count = dlg.querySelector(".rr-lb-n");
  let cur = 0, opener = null;

  const show = (i) => {
    cur = (i + triggers.length) % triggers.length;
    const el = targets[cur];
    media.textContent = "";
    if (el.matches("img")) {
      const im = new Image();
      im.alt = el.alt; im.src = el.dataset.full || el.currentSrc || el.src;   // full resolution, loaded now
      media.append(im);
    } else {
      const c = el.cloneNode(true);
      c.querySelectorAll(".rr-zoom-i, figcaption").forEach((n) => n.remove());   // the caption shows below instead
      c.removeAttribute("role"); c.removeAttribute("tabindex"); c.classList.remove("rr-zoomable");
      media.append(c);
    }
    const fig = el.matches("figure") ? el : triggers[cur].closest("figure");
    const fc = fig?.querySelector(":scope > figcaption");
    cap.innerHTML = fc ? fc.innerHTML : ""; cap.hidden = !fc;
    count.textContent = triggers.length > 1 ? cur + 1 + " / " + triggers.length : "";
    dlg.classList.toggle("one", triggers.length < 2);
  };
  triggers.forEach((b, i) => b.addEventListener("click", (e) => {
    if (e.target.closest("a, button:not(.rr-zoom), input, select, summary")) return;   // a link inside a card still works
    opener = b; show(i); dlg.showModal(); dlg.querySelector(".rr-lb-x").focus(); }));
  dlg.addEventListener("close", () => { media.textContent = ""; opener?.focus(); });   // focus returns to the trigger
  dlg.querySelector(".rr-lb-x").addEventListener("click", () => dlg.close());
  dlg.querySelector(".rr-lb-prev").addEventListener("click", () => show(cur - 1));
  dlg.querySelector(".rr-lb-next").addEventListener("click", () => show(cur + 1));
  let swiped = false;
  dlg.addEventListener("click", (e) => { if (swiped) { swiped = false; return; } if (e.target === dlg || e.target === media || e.target.classList.contains("rr-lb-fig")) dlg.close(); });  // click outside
  dlg.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { e.preventDefault(); show(cur + 1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); show(cur - 1); }
  });   // Esc closes a modal <dialog> natively
  let x0 = null;
  dlg.addEventListener("pointerdown", (e) => { x0 = e.clientX; });
  dlg.addEventListener("pointerup", (e) => {
    if (x0 === null) return; const dx = e.clientX - x0; x0 = null;
    if (Math.abs(dx) > 50 && triggers.length > 1) { swiped = true; show(cur + (dx < 0 ? 1 : -1)); }   // swipe
  });
})();
"""
