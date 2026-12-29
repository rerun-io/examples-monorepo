"""Generate the dedicated Round-2 person progress & review page (person.html)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from shutil import copyfile

from simtwin.page_gen import LIGHTBOX, STYLE
from simtwin.person_eval import CROP_NAMES, SHOWCASE_POSES, VIEWS, PersonFullResEvalReport
from simtwin.types import load_json_record

EXTRA_STYLE = r"""
main { max-width: 1220px; margin: 0 auto; padding: 28px 20px 72px; }
section { margin-top: 36px; }
.rr-wip {
  display: inline-flex; flex-wrap: wrap; gap: 10px; align-items: center;
  background: var(--rr-panel-2); border: 1px solid var(--rr-warn);
  border-radius: var(--rr-r-panel); padding: 8px 14px; margin-bottom: 16px;
  font: 500 13px/1.3 var(--rr-mono); color: var(--rr-fg);
}
.rr-wip b { color: var(--rr-warn); text-transform: uppercase; }
.scroll-x { overflow-x: auto; -webkit-overflow-scrolling: touch; }
.crop-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-top: 14px; }
.crop-card {
  background: var(--rr-panel); border: 1px solid var(--rr-border);
  border-radius: var(--rr-r-panel); padding: 12px; display: grid; gap: 8px;
}
.crop-card img {
  display: block; max-width: 100%; height: auto; cursor: zoom-in;
  border-radius: 4px; background: #141414;
}
.crop-card img.zoom100 { width: auto; max-width: 100%; image-rendering: auto; }
.crop-card figcaption { font: 500 12px/1.35 var(--rr-mono); color: var(--rr-dim); }
.good { color: #6ee7b7; font: 600 12px/1.3 var(--rr-mono); text-transform: uppercase; }
.warn { color: #fcd34d; font: 600 12px/1.3 var(--rr-mono); text-transform: uppercase; }
.bad { color: #fca5a5; font: 600 12px/1.3 var(--rr-mono); text-transform: uppercase; }
.pose-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-top: 12px; }
dialog.rr-zoom { background: rgba(0,0,0,.92); border: 0; padding: 16px; max-width: 96vw; max-height: 96vh; }
dialog.rr-zoom img { max-width: 92vw; max-height: 86vh; display: block; margin: 0 auto; }
dialog.rr-zoom button { margin-top: 10px; min-height: 44px; min-width: 44px; }
"""


@dataclass
class PersonPageConfig:
    """Inputs for building person.html alongside existing simtwin artifacts."""

    baseline_report: Path
    """Path to Step 0 baseline_report.json."""
    baseline_crops_dir: Path
    """Directory with Step 0 100%-zoom crop PNGs (crops_r1/)."""
    site_dir: Path
    """Destination directory where person.html and person_assets/ are written."""
    current_report: Path | None = None
    """Optional Round-2 current evaluation JSON for before/after comparison."""
    current_crops_dir: Path | None = None
    """Optional Round-2 100%-zoom crop PNG directory."""
    wip: bool = True
    """Whether to display the work-in-progress badge."""
    now: str = "Step 0 baseline measured; starting Step 1 pose & exposure alignment"
    """Short current status note for the WIP badge."""
    plan_notes: str = ""
    """Optional HTML or plain-text summary of Round-2 parts & progress."""


def _delta_span(val: float, higher_better: bool = True, fmt_str: str = "+.2f") -> str:
    good = (val > 0) if higher_better else (val < 0)
    cls = "good" if abs(val) > 1e-4 and good else ("bad" if abs(val) > 1e-4 else "")
    return f'<span class="{cls}">{format(val, fmt_str)}</span>'


def build_person_page(cfg: PersonPageConfig) -> Path:
    """Build person.html and copy referenced 100%-zoom crops into site_dir/person_assets/."""
    base = load_json_record(PersonFullResEvalReport, cfg.baseline_report)
    cur = load_json_record(PersonFullResEvalReport, cfg.current_report) if cfg.current_report and cfg.current_report.is_file() else None
    cfg.site_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = cfg.site_dir / "person_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    def copy_img(src: Path, prefix: str) -> str | None:
        if not src.is_file():
            return None
        dst_name = f"{prefix}_{src.name}"
        copyfile(src, assets_dir / dst_name)
        return f"person_assets/{dst_name}"

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M %Z").strip()
    wip_html = (
        f'<div class="rr-wip" data-wip="1"><b>Work in progress</b>'
        f'<span>Updated {escape(stamp)}</span><span>Now: {escape(cfg.now)}</span></div>'
        if cfg.wip
        else ""
    )

    # Top KPI strip.
    def stat_card(label: str, val: str, sub: str = "") -> str:
        sub_h = f'<p class="rr-caption" style="margin:0">{sub}</p>' if sub else ""
        return f'<div class="rr-stat"><span class="rr-label">{escape(label)}</span><b>{val}</b>{sub_h}</div>'

    if cur is not None:
        stats_html = "".join(
            [
                stat_card(
                    "PSNR (intersection)",
                    f"{cur.overall.psnr_inter:.2f} dB",
                    f"from {base.overall.psnr_inter:.2f} ({_delta_span(cur.overall.psnr_inter - base.overall.psnr_inter)} dB)",
                ),
                stat_card(
                    "PSNR (union)",
                    f"{cur.overall.psnr_union:.2f} dB",
                    f"from {base.overall.psnr_union:.2f} ({_delta_span(cur.overall.psnr_union - base.overall.psnr_union)} dB)",
                ),
                stat_card(
                    "LPIPS (union, Alex)",
                    f"{cur.overall.lpips_union:.4f}",
                    f"from {base.overall.lpips_union:.4f} ({_delta_span(cur.overall.lpips_union - base.overall.lpips_union, False, '+.4f')})",
                ),
                stat_card(
                    "SSIM (union)",
                    f"{cur.overall.ssim_union:.3f}",
                    f"from {base.overall.ssim_union:.3f} ({_delta_span(cur.overall.ssim_union - base.overall.ssim_union, True, '+.3f')})",
                ),
                stat_card(
                    "Visible Mask IoU",
                    f"{cur.overall.mask_iou:.4f}",
                    f"from {base.overall.mask_iou:.4f} ({_delta_span(cur.overall.mask_iou - base.overall.mask_iou, True, '+.4f')})",
                ),
                stat_card(
                    "Median Depth Error",
                    f"{cur.overall.depth_median_mm:.1f} mm",
                    f"from {base.overall.depth_median_mm:.1f} ({_delta_span(cur.overall.depth_median_mm - base.overall.depth_median_mm, False, '+.1f')} mm)",
                ),
            ]
        )
    else:
        stats_html = "".join(
            [
                stat_card("PSNR (intersection)", f"{base.overall.psnr_inter:.2f} dB", "Step 0 Round-1 baseline"),
                stat_card("PSNR (union)", f"{base.overall.psnr_union:.2f} dB", "Missing hair/clothes penalised"),
                stat_card("LPIPS (union, Alex)", f"{base.overall.lpips_union:.4f}", f"inter {base.overall.lpips_inter:.4f}"),
                stat_card("SSIM (union)", f"{base.overall.ssim_union:.3f}", f"inter {base.overall.ssim_inter:.3f}"),
                stat_card("Visible Mask IoU", f"{base.overall.mask_iou:.4f}", f"depth {base.overall.depth_median_mm:.1f} mm"),
                stat_card("Eval grid", f"{base.resolution_wh[0]}×{base.resolution_wh[1]}", f"{len(base.held_out_frames)} held-out frames × 4 views"),
            ]
        )

    # Per-view table.
    view_rows = ""
    for v in VIEWS:
        bm = base.per_view[v]
        if cur is not None and v in cur.per_view:
            cm = cur.per_view[v]
            view_rows += (
                f"<tr><td>{escape(v.title())}</td>"
                f"<td class='num'>{bm.psnr_inter:.2f} → <b>{cm.psnr_inter:.2f}</b></td>"
                f"<td class='num'>{bm.psnr_union:.2f} → <b>{cm.psnr_union:.2f}</b></td>"
                f"<td class='num'>{bm.ssim_union:.3f} → <b>{cm.ssim_union:.3f}</b></td>"
                f"<td class='num'>{bm.lpips_union:.4f} → <b>{cm.lpips_union:.4f}</b></td>"
                f"<td class='num'>{bm.mask_iou:.4f} → <b>{cm.mask_iou:.4f}</b></td></tr>"
            )
        else:
            view_rows += (
                f"<tr><td>{escape(v.title())}</td>"
                f"<td class='num'>{bm.psnr_inter:.2f}</td>"
                f"<td class='num'>{bm.psnr_union:.2f}</td>"
                f"<td class='num'>{bm.ssim_inter:.3f} / {bm.ssim_union:.3f}</td>"
                f"<td class='num'>{bm.lpips_inter:.4f} / {bm.lpips_union:.4f}</td>"
                f"<td class='num'>{bm.mask_iou:.4f}</td></tr>"
            )

    # Per-crop table.
    crop_rows = ""
    for cname in CROP_NAMES:
        bc = base.per_crop[cname]
        if cur is not None and cname in cur.per_crop:
            cc = cur.per_crop[cname]
            beats_r1 = cc.psnr_union >= bc.psnr_union and cc.lpips_union <= bc.lpips_union
            gate_cell = '<span class="good">Beats R1</span>' if beats_r1 else '<span class="bad">Below R1 (WIP)</span>'
            crop_rows += (
                f"<tr><td>{escape(cname.title())}</td>"
                f"<td class='num'>{bc.psnr_inter:.2f} → <b>{cc.psnr_inter:.2f}</b></td>"
                f"<td class='num'>{bc.psnr_union:.2f} → <b>{cc.psnr_union:.2f}</b></td>"
                f"<td class='num'>{bc.lpips_union:.4f} → <b>{cc.lpips_union:.4f}</b></td>"
                f"<td class='num'>{bc.mask_iou:.4f} → <b>{cc.mask_iou:.4f}</b></td>"
                f"<td class='num'>{bc.missing_gt_pct:.1f}% → <b>{cc.missing_gt_pct:.1f}%</b></td>"
                f"<td>{gate_cell}</td></tr>"
            )
        else:
            crop_rows += (
                f"<tr><td>{escape(cname.title())}</td>"
                f"<td class='num'>{bc.psnr_inter:.2f}</td>"
                f"<td class='num'>{bc.psnr_union:.2f}</td>"
                f"<td class='num'>{bc.lpips_inter:.4f} / {bc.lpips_union:.4f}</td>"
                f"<td class='num'>{bc.mask_iou:.4f}</td>"
                f"<td class='num'>{bc.missing_gt_pct:.1f}%</td>"
                f"<td>Baseline</td></tr>"
            )

    # Held-out view table (3-camera fit -> 4th camera test).
    ho_rows = ""
    for v, bm in base.held_out_view.items():
        ho_rows += (
            f"<tr><td>Held-out {escape(v.title())} (fit on other 3 cams)</td>"
            f"<td class='num'>{bm.psnr_inter:.2f}</td>"
            f"<td class='num'>{bm.psnr_union:.2f}</td>"
            f"<td class='num'>{bm.ssim_union:.3f}</td>"
            f"<td class='num'>{bm.lpips_union:.4f}</td>"
            f"<td class='num'>{bm.mask_iou:.4f}</td></tr>"
        )

    # Step 0 causal ablation table.
    ab_rows = ""
    for ab in base.ablations:
        ab_rows += (
            f"<tr><td><b>{escape(ab.cause)}</b><br><span class='rr-caption'>{escape(ab.label)}</span></td>"
            f"<td class='num'>{ab.psnr_inter:.2f} ({_delta_span(ab.delta_psnr_inter)})</td>"
            f"<td class='num'>{ab.psnr_union:.2f} ({_delta_span(ab.delta_psnr_union)})</td>"
            f"<td class='num'>{ab.lpips_union:.4f} ({_delta_span(ab.delta_lpips_union, False, '+.4f')})</td>"
            f"<td><span class='rr-caption'>{escape(ab.notes)}</span></td></tr>"
        )

    # 2D pose shift table.
    shift_rows = "".join(
        f"<tr><td>{escape(ps.region.title())}</td><td class='num'>{ps.median_shift_px:.1f} px</td>"
        f"<td class='num'>{ps.p90_shift_px:.1f} px</td><td class='num'>{ps.max_shift_px:.1f} px</td>"
        f"<td class='num'>({ps.mean_dx_px:+.1f}, {ps.mean_dy_px:+.1f}) px</td></tr>"
        for ps in base.pose_shifts
    )

    # 100%-zoom visual crop gallery per part across key poses (standing f=10, gripping f=228, bent f=447, closest f=753).
    crop_gallery = ""
    for cname in CROP_NAMES:
        view_for_part = "back" if cname == "hair" else ("left" if cname in ("trousers", "shoes") else "front")
        cards = ""
        for f_id in (10, 228, 447, 753):
            fname = f"f{f_id:04d}_{view_for_part}_{cname}.png"
            b_src = copy_img(cfg.baseline_crops_dir / fname, "r1")
            c_src = copy_img(cfg.current_crops_dir / fname, "r2") if cfg.current_crops_dir else None
            if b_src is None and c_src is None:
                continue
            pose_tag = {10: "f=10 standing", 228: "f=228 gripping", 447: "f=447 bent drag", 753: "f=753 close-up"}.get(f_id, f"f={f_id}")
            if c_src is not None and b_src is not None:
                cards += (
                    f'<figure class="crop-card">'
                    f'<img class="zoom100" src="{b_src}" alt="{escape(cname)} before">'
                    f'<figcaption>Before (Round 1) · {escape(pose_tag)} ({escape(view_for_part)}) · Capture | Render | 4× Error</figcaption>'
                    f'<img class="zoom100" src="{c_src}" alt="{escape(cname)} after">'
                    f'<figcaption>After (Round 2) · {escape(pose_tag)} ({escape(view_for_part)}) · Capture | Render | 4× Error</figcaption>'
                    f"</figure>"
                )
            elif b_src is not None:
                cards += (
                    f'<figure class="crop-card">'
                    f'<img class="zoom100" src="{b_src}" alt="{escape(cname)} baseline">'
                    f'<figcaption>Step 0 baseline · {escape(pose_tag)} ({escape(view_for_part)}) · Capture | R1 Render | 4× Error (100% zoom)</figcaption>'
                    f"</figure>"
                )
        if cards:
            crop_gallery += f"<h3>{escape(cname.title())} (100% capture pixels)</h3><div class='crop-grid'>{cards}</div>"

    # Full-body 5 showcase poses (standing, gripping, bent, close-up, end standing).
    pose_cards = ""
    for f_id in SHOWCASE_POSES:
        for cam_v in ("front", "left"):
            fname = f"f{f_id:04d}_{cam_v}_full.png"
            b_src = copy_img(cfg.baseline_crops_dir / fname, "r1")
            c_src = copy_img(cfg.current_crops_dir / fname, "r2") if cfg.current_crops_dir else None
            if c_src is not None:
                pose_cards += (
                    f'<figure class="crop-card"><img src="{c_src}" alt="pose {f_id} {cam_v}">'
                    f'<figcaption>Round 2 · f={f_id} ({f_id / 30:.1f}s) · {escape(cam_v)} · Capture | Render</figcaption></figure>'
                )
            elif b_src is not None:
                pose_cards += (
                    f'<figure class="crop-card"><img src="{b_src}" alt="pose {f_id} {cam_v}">'
                    f'<figcaption>Step 0 baseline · f={f_id} ({f_id / 30:.1f}s) · {escape(cam_v)} · Capture | R1 Render</figcaption></figure>'
                )

    plan_section = f"<section><small>Plan</small><h2>Round-2 Fix Order</h2>{cfg.plan_notes}</section>" if cfg.plan_notes else ""

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Simtwin Round 2 · Person Reconstruction</title><link rel="icon" href="data:,"><style>{STYLE}\n{EXTRA_STYLE}</style></head><body><main>
{wip_html}
<hr class="rr-brand-rule">
<p class="rr-label on">Simtwin &nbsp; / &nbsp; Round 2 &nbsp; / &nbsp; Person Only</p>
<h1>Person reconstruction · PSNR &amp; separate meshes</h1>
<p>Full-resolution ({base.resolution_wh[0]}×{base.resolution_wh[1]}) held-out evaluation on {len(base.held_out_frames)} fixed frames
(never used for fitting) across all 4 cameras. Missing hair, garment, or shoe edges are scored on the mask union composited over the real room plate.
The Round-1 scene page (<a href="index.html">index.html</a>) stays unchanged.</p>
<div class="rr-stats">{stats_html}</div>

<section><small>00 / Error Split</small><h2>Step 0 · Where the Round-1 error comes from</h2>
<p>One cause swapped at a time against the Round-1 baseline at full capture resolution. Deltas are relative to Round 1 on the same frames.</p>
<div class="scroll-x"><table class="rr-table">
<thead><tr><th>Cause / swap</th><th class="num">PSNR inter (Δ)</th><th class="num">PSNR union (Δ)</th><th class="num">LPIPS union (Δ)</th><th>Findings</th></tr></thead>
<tbody>{ab_rows}</tbody></table></div>

<h3>Measured 2D reprojection shift (render vs capture at 1536×1152)</h3>
<div class="scroll-x"><table class="rr-table">
<thead><tr><th>Region</th><th class="num">Median shift</th><th class="num">90th pct</th><th class="num">Max shift</th><th class="num">Mean (dx, dy)</th></tr></thead>
<tbody>{shift_rows}</tbody></table></div>

<h3>Held-out view test (fit on 3 cameras, test on 4th)</h3>
<div class="scroll-x"><table class="rr-table">
<thead><tr><th>Split</th><th class="num">PSNR inter</th><th class="num">PSNR union</th><th class="num">SSIM union</th><th class="num">LPIPS union</th><th class="num">Mask IoU</th></tr></thead>
<tbody>{ho_rows}</tbody></table></div>
</section>

{plan_section}

<section><small>01 / Breakdown</small><h2>Per-view and per-crop scores (1536×1152)</h2>
<div class="scroll-x"><table class="rr-table">
<thead><tr><th>View</th><th class="num">PSNR inter</th><th class="num">PSNR union</th><th class="num">SSIM</th><th class="num">LPIPS (Alex)</th><th class="num">Mask IoU</th></tr></thead>
<tbody>{view_rows}</tbody></table></div>
<h3>Anatomical crops</h3>
<div class="scroll-x"><table class="rr-table">
<thead><tr><th>Crop</th><th class="num">PSNR inter</th><th class="num">PSNR union</th><th class="num">LPIPS (Alex)</th><th class="num">Mask IoU</th><th class="num">Missed GT px</th><th>R1 Gate</th></tr></thead>
<tbody>{crop_rows}</tbody></table></div>
</section>

<section><small>02 / 100% Zoom</small><h2>Part crops · Capture vs. Render at 1:1 pixels</h2>
<p>Click any crop to zoom. Each strip shows <strong>Capture | Render composited over room plate | 4× absolute RGB error</strong>.</p>
{crop_gallery}
</section>

<section><small>03 / 5 Poses</small><h2>Full-body showcase poses (standing, gripping, bent drag, close-up)</h2>
<div class="pose-strip">{pose_cards}</div>
</section>
</main><script>{LIGHTBOX}</script></body></html>"""

    out_path = cfg.site_dir / "person.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
