"""Build the K1 hang deep-dive page from the logs in the k1-stereo-depth worktree.

Run: python3 /tmp/k1page/build.py [--final]
Writes /tmp/fleet-artifacts/k1/k1-hang-deep-dive.html and its media folder.
"""

import html
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

FINAL = "--final" in sys.argv
WT = Path("/home/pablo/.paseo/worktrees/26sr02x6/k1-stereo-depth")
SKILL = Path("/home/pablo/.claude/skills/html-artifacts/assets")
OUT = Path("/tmp/fleet-artifacts/k1")
MEDIA = OUT / "k1-hang-deep-dive-media"
sys.path.insert(0, str(SKILL))
from rerun_figure import chart_html  # noqa: E402

e = html.escape
MEDIA.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- media
for f in Path("/tmp/k1page/booster").glob("*.txt"):
    shutil.copy(f, MEDIA / f.name)
depth_src = WT / "media/k1_htp_544_w8a8_pct999_cle.png"
depth_web = MEDIA / "k1-depth-544-htp-vs-5090.webp"
depth_full = MEDIA / "k1-depth-544-htp-vs-5090.png"
if not depth_web.exists():
    subprocess.run(["magick", str(depth_src), "-resize", "1600x", "-quality", "82", str(depth_web)], check=True)
    shutil.copy(depth_src, depth_full)

# ---------------------------------------------------------------- data from logs
P2 = WT / "logs/k1_phase2_2026-12-15"


def trace(name: str) -> list[tuple[float, float, float, float]]:
    pts = []
    for line in (P2 / name).read_text().splitlines():
        m = re.match(r"\[safe\] start cpu=([\d.]+) gpu=([\d.]+) nsp=([\d.]+)", line)
        if m:
            pts.append((0.0, *map(float, m.groups())))
        m = re.match(r"\[trace\] t=\s*([\d.]+) cpu=([\d.]+) gpu=([\d.]+) nsp=([\d.]+)", line)
        if m:
            pts.append(tuple(map(float, m.groups())))
    return pts


RUNS = [
    ("item 1 replay · 544×448", "item1_las2s_head16_544_stand75.replay668.out", "#22b5e6"),
    ("item 1b replay · 544×448", "item1b_las2s_head16_544_ta20.replay668.out", "#de7df3"),
    ("item 2 probe · 448×352", "item2_las2s_head16_448x352.probe10.out", "#6cefb4"),
]
traces = {label: (trace(f), c) for label, f, c in RUNS}
hang3_start = trace("item2_las2s_head16_448x352.replay668.out")[0]  # (0, cpu, gpu, nsp)


def state(path: Path) -> list[tuple[datetime, float, float]]:
    out = []
    for line in path.read_text().splitlines():
        m = re.match(r"(\S+ \S+) up=\S+ cpu=(\d+) gpu=(\d+)", line)
        if m:
            out.append((datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S"), int(m[2]) / 1000, int(m[3]) / 1000))
    return out


st3 = state(WT / "logs/k1diag_hang3_2026-12-15/state.log")
# run starts (session.log is US Central; the K1 clock = Central + 14 h + about 2 s)
runs3 = []
for line in (P2 / "session.log").read_text().splitlines():
    m = re.match(r"(\S+ \S+) CST \[(\S+)\] CMD \[(\w+)\]", line)
    if m:
        t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S") + timedelta(hours=14, seconds=2)
        runs3.append((t, m[2].split("_")[0], m[3]))

# ---------------------------------------------------------------- svg helpers
SANS = '-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif'
MONO = '"JetBrains Mono",ui-monospace,Menlo,Consolas,monospace'
FG, TXT, DIM, LINE, BAD, WARN, GOOD = "#f5f5f5", "#a1a1a1", "#8f8f8f", "#2f3338", "#ff6b5e", "#f6da75", "#6cefb4"


def t(x, y, s, fs, fill=TXT, anchor="start", mono=False, weight=400, cls=""):
    c = f' class="{cls}"' if cls else ""
    fam = MONO if mono else SANS
    return f'<text{c} x="{x:.1f}" y="{y:.1f}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}" font-family=\'{fam}\' font-weight="{weight}">{e(s)}</text>'


def both(wide: str, phone: str, label: str) -> str:
    return (f'<div class="dual" role="img" aria-label="{e(label)}"><div class="dual-w">{wide}</div>'
            f'<div class="dual-p">{phone}</div></div>')


# ---- 1. timeline of the three hangs: x = seconds from the run start
def timeline_svg(phone: bool) -> str:
    W = 480 if phone else 960
    fs = 19 if phone else 14
    x0, x1 = (24, W - 24) if phone else (250, W - 30)
    tmin, tmax = -2, 32

    def X(s):
        return x0 + (s - tmin) / (tmax - tmin) * (x1 - x0)

    lanes = [
        ("Hang 1", "Dec 14 21:19 Central · 11:19 robot", "first run of a new 14 MB NPU model",
         [("win", 0, 30, "froze somewhere in this 30 s"), ("ok", 0, "last status stamp 11:18:59"), ("miss", 30, "11:19:29 stamp never written")],
         "x = 0: last sign of life (start not logged)"),
        ("Hang 2", "Dec 14 22:47 Central · 12:47 robot", "NPU burst 768×640 + GPU SLAM + CPU",
         [("ahb", 5.3, 6.2, "10 × AHB lines"), ("win", 9.9, 12, "froze"), ("ok", 9.9, "last kernel line 12:47:14.9"),
          ("miss", 12, "4 s logger sample missing"), ("miss", 30, "30 s status stamp missing")],
         "x = 0: 12:47:05, about when the run started"),
        ("Hang 3", "Dec 15 09:22 Central · 23:22 robot", "NPU only, 448×352, burst profile",
         [("win", 0.3, 1.0, "froze"), ("ok", 0.3, "tensor list printed"), ("miss", 1.0, "1 s monitor line never came")],
         "x = 0: run start"),
    ]
    body = []
    y = 44 if phone else 40
    axis_top = y
    for i, (name, when, what, ev, zero) in enumerate(lanes):
        if phone:
            body.append(t(x0, y + fs, f"{name} · {when}", fs - 1, FG, weight=600))
            body.append(t(x0, y + fs * 2.3, what, fs - 3, TXT))
            ly = y + fs * 4.2
        else:
            body.append(t(16, y + 18, name, fs + 2, FG, weight=600))
            body.append(t(16, y + 38, when, fs - 2, DIM))
            body.append(t(16, y + 56, what, fs - 2, TXT))
            ly = y + 34
        body.append(f'<line x1="{X(tmin):.1f}" y1="{ly}" x2="{X(tmax):.1f}" y2="{ly}" stroke="#555" stroke-width="1.5"/>')
        body.append(f'<g class="m-pop" style="--i:{i}"><circle cx="{X(0):.1f}" cy="{ly}" r="6" fill="{FG}"/></g>')
        rows = 0
        for item in ev:
            kind = item[0]
            if kind in ("win", "ahb"):
                a, b = X(item[1]), X(item[2])
                if kind == "win":
                    body.append(f'<rect class="m-fade" style="--i:{i + 2}" x="{a:.1f}" y="{ly - 9}" width="{max(b - a, 6):.1f}" height="18" rx="3" fill="{BAD}" fill-opacity=".35" stroke="{BAD}"/>')
                    lx, anc = ((a + b) / 2, "middle") if b - a > 120 else (b + 8, "start")
                    body.append(t(lx, ly - 14, item[3], fs - 3, BAD, anc, cls="m-fade"))
                else:
                    body.append(f'<rect x="{a:.1f}" y="{ly - 6}" width="{b - a:.1f}" height="12" fill="{WARN}"/>')
                    body.append(t(a - 6, ly - 14, item[3], fs - 3, WARN, "end" if phone else "middle"))
                continue
            x = X(item[1])
            col = GOOD if kind == "ok" else BAD
            if kind == "ok":
                body.append(f'<circle cx="{x:.1f}" cy="{ly}" r="5" fill="{col}"/>')
            else:
                body.append(f'<path d="M{x - 5:.1f} {ly - 5}l10 10M{x + 5:.1f} {ly - 5}l-10 10" stroke="{col}" stroke-width="2"/>')
            rows += 1
            yy = ly + 12 + rows * (fs + 4)
            anchor = "end" if x > (x0 + x1) / 2 else "start"
            body.append(f'<line x1="{x:.1f}" y1="{ly + 7}" x2="{x:.1f}" y2="{yy - fs + 4}" stroke="{col}" stroke-width="1" stroke-dasharray="2 3"/>')
            body.append(t(x + (-5 if anchor == "end" else 5), yy, item[2], fs - 3, col, anchor))
        zy = ly + 12 + (rows + 1) * (fs + 4)
        body.append(t(X(tmax), zy, zero, fs - 4, DIM, "end"))
        y = zy + (fs * 1.6 if phone else 22)
    axis_bottom = y - 6
    H = int(y + 26)
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">',
         t(x0 if phone else 16, 22, "SECONDS AFTER THE RUN STARTED", fs - 4, DIM, mono=True)]
    for sec in range(0, 31, 5):
        s.append(f'<line x1="{X(sec):.1f}" y1="{axis_top}" x2="{X(sec):.1f}" y2="{axis_bottom}" stroke="{LINE}" stroke-width="1"/>')
        s.append(t(X(sec), H - 8, f"{sec} s", fs - 3, DIM, "middle", mono=True))
    s.extend(body)
    s.append("</svg>")
    return "".join(s)


# ---- 2. temperature at each hang vs good runs vs trip points
def temps_svg(phone: bool) -> str:
    W = 480 if phone else 960
    fs = 19 if phone else 14
    lx = 24 if phone else 300
    x0, x1 = (lx, W - 24)
    lo, hi = 60, 112
    rows = [
        ("Hang 1 · start", {"CPU": 95.0, "GPU": 84.0}, BAD),
        ("Hang 2 · last sample", {"CPU": 94.7, "GPU": 84.4}, BAD),
        ("Hang 3 · start", {"CPU": hang3_start[1], "GPU": hang3_start[2], "NPU": hang3_start[3]}, BAD),
        ("Good: 60 fps replay + SLAM (task-546)", {"CPU": 96.2, "GPU": 86.8}, GOOD),
        ("Good: item 1b replay, peak", {"CPU": 91.5, "GPU": 78.1, "NPU": 92.3}, GOOD),
        ("Good: item 1 replay, peak", {"CPU": 90.7, "GPU": 76.9, "NPU": 91.1}, GOOD),
    ]
    shapes = {"CPU": "circle", "GPU": "square", "NPU": "diamond"}
    rh = 64 if phone else 38
    top = 110 if phone else 84
    H = top + rh * len(rows) + 30

    def X(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)

    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    for v in range(60, 113, 10):
        s.append(f'<line x1="{X(v):.1f}" y1="{top - 14}" x2="{X(v):.1f}" y2="{H - 30}" stroke="{LINE}"/>')
        s.append(t(X(v), H - 10, f"{v} °C", fs - 3, DIM, "middle", mono=True))
    for v, lab, dy in ((95, "GPU / NPU slow-down 95 °C", fs + 2), (108, "CPU slow-down 108 °C", 0)):
        s.append(f'<line x1="{X(v):.1f}" y1="{top - 30 - dy}" x2="{X(v):.1f}" y2="{H - 30}" stroke="{WARN}" stroke-dasharray="5 4" stroke-width="1.5"/>')
        s.append(t(X(v) - 4, top - 34 - dy, lab, fs - 4, WARN, "end"))
    # key
    kx = x0
    for name, shp in shapes.items():
        s.append(glyph(shp, kx + 6, 18, FG))
        s.append(t(kx + 18, 23, name, fs - 3, TXT))
        kx += 70 if not phone else 80
    for i, (name, vals, col) in enumerate(rows):
        y = top + i * rh
        cy = y + (fs + 12 if phone else 10)
        if phone:
            s.append(t(x0, y + fs - 4, name, fs - 3, col))
        else:
            s.append(t(lx - 14, cy + 5, name, fs - 1, col, "end"))
        s.append(f'<line x1="{x0}" y1="{cy}" x2="{x1}" y2="{cy}" stroke="{LINE}"/>')
        for j, (k, v) in enumerate(vals.items()):
            s.append(f'<g class="m-pop" style="--i:{i}">{glyph(shapes[k], X(v), cy, col)}</g>')
    s.append("</svg>")
    return "".join(s)


def glyph(shape, x, y, col):
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{col}"/>'
    if shape == "square":
        return f'<rect x="{x - 5.5:.1f}" y="{y - 5.5:.1f}" width="11" height="11" fill="none" stroke="{col}" stroke-width="2"/>'
    return f'<path d="M{x:.1f} {y - 7:.1f}l7 7l-7 7l-7 -7z" fill="none" stroke="{col}" stroke-width="2"/>'


# ---- 3. NPU temperature during burst runs vs the hang-3 start
def nsp_svg(phone: bool) -> str:
    W = 480 if phone else 960
    fs = 19 if phone else 14
    x0, x1 = (56, W - 16) if phone else (70, W - 220)
    top, H = (100, 460) if phone else (30, 330)
    y0, y1 = H - 40, top
    lo, hi = 60, 100
    tmax = 10.5

    def X(v):
        return x0 + v / tmax * (x1 - x0)

    def Y(v):
        return y0 - (v - lo) / (hi - lo) * (y0 - y1)

    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    for v in range(60, 101, 10):
        s.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{LINE}"/>')
        s.append(t(x0 - 8, Y(v) + 5, f"{v}", fs - 3, DIM, "end", mono=True))
    for sec in range(0, 11, 2):
        s.append(t(X(sec), y0 + 22, f"{sec} s", fs - 3, DIM, "middle", mono=True))
    for v, lab in ((95, "slow-down trip 95 °C"), (94, "our abort 94 °C")):
        s.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{WARN}" stroke-dasharray="5 4" stroke-width="{1.5 if v == 95 else 1}"/>')
        if not phone:
            s.append(t(x1 + 8, Y(v) + (-2 if v == 95 else 14), lab, fs - 3, WARN))
    if phone:
        s.append(t(x1, Y(95) - 8, "trip 95 · abort 94 °C", fs - 4, WARN, "end"))
    ky = 24
    for i, (label, (pts, col)) in enumerate(traces.items()):
        d = "M" + " L".join(f"{X(p[0]):.1f} {Y(p[3]):.1f}" for p in pts)
        s.append(f'<path class="m-draw" style="--i:{i}" pathLength="1" d="{d}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        last = pts[-1]
        if not phone:
            s.append(t(x1 + 8, Y(78) + i * 22, label, fs - 3, col))
        else:
            s.append(f'<rect x="{x0}" y="{ky + i * 24 - 10}" width="14" height="4" fill="{col}"/>')
            s.append(t(x0 + 20, ky + i * 24 - 3, label, fs - 2, col))
    hx, hy = X(0), Y(hang3_start[3])
    s.append(f'<g class="m-pop" style="--i:4"><path d="M{hx - 8:.1f} {hy - 8:.1f}l16 16M{hx + 8:.1f} {hy - 8:.1f}l-16 16" stroke="{BAD}" stroke-width="3"/></g>')
    s.append(t(hx + 14, hy + 22, f"hang 3: froze here at {hang3_start[3]} °C", fs - 2, BAD, cls="m-fade"))
    s.append(t(x0, H - 4 if not phone else H - 2, "NPU (nspss) °C, 1 s monitor", fs - 4, DIM) if False else "")
    s.append("</svg>")
    return "".join(s)


# ---- 4. hang-3 session: CPU/GPU logger trace with run markers, ends at the freeze
def session_svg(phone: bool) -> str:
    W = 480 if phone else 960
    fs = 19 if phone else 14
    x0, x1 = (52, W - 14) if phone else (60, W - 20)
    top, H = (84, 400) if phone else (36, 300)
    y0, y1 = H - 40, top
    lo, hi = 60, 100
    ta, tb = st3[0][0], st3[-1][0] + timedelta(seconds=20)
    span = (tb - ta).total_seconds()

    def X(dt):
        return x0 + (dt - ta).total_seconds() / span * (x1 - x0)

    def Y(v):
        return y0 - (v - lo) / (hi - lo) * (y0 - y1)

    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    for v in range(60, 101, 10):
        s.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{LINE}"/>')
        s.append(t(x0 - 8, Y(v) + 5, f"{v}", fs - 3, DIM, "end", mono=True))
    m = ta.replace(second=0) + timedelta(minutes=1)
    while m < tb:
        if m.minute % 5 == 0:
            s.append(t(X(m), y0 + 22, m.strftime("%H:%M"), fs - 3, DIM, "middle", mono=True))
        m += timedelta(minutes=1)
    for i, (rt, item, kind) in enumerate(runs3):
        x = X(rt)
        col = BAD if (item == "item2" and kind == "replay668") else "#5e6672"
        s.append(f'<line x1="{x:.1f}" y1="{y1 - 6}" x2="{x:.1f}" y2="{y0}" stroke="{col}" stroke-width="{2 if col == BAD else 1}" stroke-dasharray="3 3"/>')
    for idx, col, name in ((1, "#22b5e6", "CPU"), (2, "#de7df3", "GPU")):
        d = "M" + " L".join(f"{X(p[0]):.1f} {Y(p[idx]):.1f}" for p in st3)
        s.append(f'<path class="m-draw" style="--i:{idx}" pathLength="1" d="{d}" fill="none" stroke="{col}" stroke-width="1.8"/>')
    lx, ly = x0 + 10, 16
    for col, name in (("#22b5e6", "CPU max"), ("#de7df3", "GPU max"), ("#5e6672", "our NPU run starts"), (BAD, "hang 3")):
        lf = fs - 2 if phone else fs - 4
        w = len(name) * lf * 0.6 + 40
        if lx + w > W:
            lx, ly = x0 + 10, ly + lf + 8
        s.append(f'<rect x="{lx}" y="{ly - 4}" width="14" height="4" fill="{col}"/>')
        s.append(t(lx + 20, ly + 4, name, lf, TXT))
        lx += w
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------- charts from rerun_figure
ahb_counts = {}
for line in (WT / "logs/k1diag_night_2026-12-14/kmsg.log").read_text().splitlines():
    if "AHB bus error" in line:
        hm = line.split()[2][:5]
        ahb_counts[hm] = ahb_counts.get(hm, 0) + 1
ahb_rows = [[f"{k} {'HANG 2' if k == '12:47' else 'completed'}", v] for k, v in sorted(ahb_counts.items())]
ahb_chart = chart_html({"bars": {"title": "kgsl AHB lines per minute, night of Dec 14 (robot clock)", "unit": "lines", "rows": ahb_rows}})

slam_chart = chart_html({"pairs": {"title": "slam-rs on the K1 today, frames per second (mean of 3 runs)", "unit": "Hz",
                                   "a": "before (b6e116c7a)", "b": "after (9d03cc962)",
                                   "rows": [["CPU lane, cores 3,6,7", "513.9", "736.4"], ["Adreno 740 GPU lane", "456.0", "510.7"]]}})
lane_chart = chart_html({"pairs": {"title": "CPU lane vs Adreno GPU lane, same build, Hz", "unit": "Hz",
                                   "a": "CPU lane", "b": "Adreno lane",
                                   "rows": [["before b6e116c7a", "513.9", "456.0"], ["after 9d03cc962", "736.4", "510.7"]]}})
lane_p_chart = chart_html({"pairs": {"title": "CPU lane vs Adreno lane, p50 / p95 track time after the change, ms", "unit": "ms",
                                     "a": "CPU lane", "b": "Adreno lane",
                                     "rows": [["p50", "1.005", "1.499"], ["p95", "2.879", "3.844"]]}})
fps_chart = chart_html({"bars": {"title": "Stereo depth end-to-end fps measured on the K1 NPU (runs that completed)", "unit": "fps",
                                 "rows": [["Live 544×448 + SLAM (569)", "59.97"],
                                          ["Replay 544×448 + SLAM (546)", "60.44"],
                                          ["Replay 544×448 + SLAM (578)", "60.62"],
                                          ["Item 1, 544×448, NPU only", "76.5"],
                                          ["Item 1b, 544×448, NPU only", "77.6"],
                                          ["Item 2 probe, 448×352", "111.9"],
                                          ["ZipStereo-S + SLAM (1082)", "236.69"]]}})

# ---------------------------------------------------------------- page text
WHATSAPP = """Hello Booster support team,
Our K1 freezes completely when we run a model on the NPU (Hexagon HTP). No ping, no logs, and it does not reboot by itself; only a power cycle brings it back. The robot is in damping mode and we run inference only.
Versions: firmware 1.8.0.9 (2026-09-14), system image 2026_01_23, kernel 5.15.153 (built 2025-10-29), Qualcomm QNN 2.28 on HTP v73 (QCS8550).
It happened 3 times in about 30 NPU runs, each time within seconds of an NPU run starting. Robot clock (UTC+8): 2026-12-15 11:19, 12:47 and 23:22.
It is not heat (NPU at 69 °C the last time), not memory (8.7 GB free) and not Wi-Fi. The kernel log shows nothing before the freeze.
Our questions:
1. Is there a newer BSP, kernel, FastRPC/cDSP or QNN build for the K1 than ours? Does firmware V1.9 update them?
2. Is a freeze at NPU (HTP) session start a known problem? Is there a fix or a setting to avoid it?
3. dload_mode is "full", so we think the board waits in download mode. How can we collect the ramdump, or turn this off safely?
4. Does the QCS8550 board have a debug UART / serial console or a USB port for download mode (EDL), and where?
I attach a kernel-log excerpt, the versions and a timeline. We can also send a booster-cli log zip. Thank you!"""

ATTACH = [
    ("k1-hang-kmsg-excerpt.txt", "Kernel log around hangs 2 and 3, plus the AHB line counts"),
    ("k1-versions.txt", "Versions, kernel panic settings, thermal trip points, boot warnings"),
    ("k1-hang-timeline.txt", "The three freezes: what ran, temperatures, last signs of life"),
]


def icon(paths: str, size=18) -> str:
    return (f'<svg aria-hidden="true" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')


ICON_COPY = icon('<path d="M7 9.667a2.667 2.667 0 0 1 2.667 -2.667h8.666a2.667 2.667 0 0 1 2.667 2.667v8.666a2.667 2.667 0 0 1 -2.667 2.667h-8.666a2.667 2.667 0 0 1 -2.667 -2.667z"/><path d="M4.012 16.737a2 2 0 0 1 -1.012 -1.737v-10c0 -1.1 .9 -2 2 -2h10c.75 0 1.158 .385 1.5 1"/>')
ICON_FILE = icon('<path d="M14 3v4a1 1 0 0 0 1 1h4"/><path d="M17 21h-10a2 2 0 0 1 -2 -2v-14a2 2 0 0 1 2 -2h7l5 5v11a2 2 0 0 1 -2 2z"/><path d="M9 9l1 0"/><path d="M9 13l6 0"/><path d="M9 17l6 0"/>')
ICON_PROGRESS = icon('<path d="M10 20.777a8.942 8.942 0 0 1 -2.48 -.969"/><path d="M14 3.223a9.003 9.003 0 0 1 0 17.554"/><path d="M4.579 17.093a8.961 8.961 0 0 1 -1.227 -2.592"/><path d="M3.124 10.5c.16 -.95 .468 -1.85 .9 -2.675l.169 -.305"/><path d="M6.907 4.579a8.954 8.954 0 0 1 3.093 -1.356"/>', 16)

now = datetime.now(UTC).strftime("%H:%M")
wip = "" if FINAL else (f'<div class="rr-wip" data-wip role="status">{ICON_PROGRESS}Work in progress <span>updated '
                        f'<time>{now} UTC</time></span><span class="rr-wip-now">Now: adding the Debug access section.</span></div>')

kmsg2 = "\n".join(l.split(" robot kernel: ")[0][7:22] + "  " + l.split(" robot kernel: ")[1][:96]
                  for l in (WT / "logs/k1diag_night_2026-12-14/kmsg.log").read_text().splitlines()
                  if "irq_count" not in l)
kmsg2 = "\n".join(kmsg2.splitlines()[-8:])
kmsg3 = "\n".join(l.split(" robot kernel: ")[0][7:22] + "  " + l.split(" robot kernel: ")[1][:96]
                  for l in (WT / "logs/k1diag_hang3_2026-12-15/kmsg.log").read_text().splitlines()
                  if "irq_count" not in l)
kmsg3 = "\n".join(kmsg3.splitlines()[-6:])
st2 = "\n".join(l.split(" rx=")[0] for l in (WT / "logs/k1diag_night_2026-12-14/state.log").read_text().splitlines()[-3:])
st3txt = "\n".join(l.split(" rx=")[0] for l in (WT / "logs/k1diag_hang3_2026-12-15/state.log").read_text().splitlines()[-3:])
out3 = (P2 / "item2_las2s_head16_448x352.replay668.out").read_text().strip()

PAGE_CSS = """
main { max-width: 1200px; margin: 0 auto; padding: 24px 20px 96px; }
.lead { font-size: 17px; color: var(--rr-subtle); max-width: 62ch; }
section { margin: 72px 0; scroll-margin-top: 16px; }
section > h2 { margin-bottom: 6px; }
.sub { margin: 0 0 18px; color: var(--rr-text); }
nav.toc { display: flex; flex-wrap: wrap; gap: 8px; margin: 18px 0 0; }
nav.toc a { display: inline-flex; align-items: center; min-height: 44px; padding: 0 14px; border: 1px solid var(--rr-border-strong);
  border-radius: 999px; text-decoration: none; font: 500 12px/1 var(--rr-mono); text-transform: uppercase; color: var(--rr-subtle); }
.answer { display: grid; gap: 18px; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 900px) { .answer-text { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.1fr); gap: 28px; } }
.verdict { font-size: 19px; line-height: 1.45; color: var(--rr-fg); margin: 0 0 12px; max-width: none; }
.sure { display: grid; gap: 8px; margin: 0; padding: 0; list-style: none; }
.sure li { display: grid; grid-template-columns: 92px minmax(0, 1fr); gap: 10px; align-items: baseline; }
.tag { font: 600 11px/1.6 var(--rr-mono); text-transform: uppercase; letter-spacing: .03em; padding: 2px 8px; border-radius: 999px;
  border: 1px solid currentColor; text-align: center; }
.tag.g { color: var(--rr-good); } .tag.w { color: var(--rr-warn); } .tag.b { color: var(--rr-bad); } .tag.d { color: var(--rr-dim); }
.fix { margin-top: 14px; }
.fig { margin: 0; background: var(--rr-figure); border-radius: var(--rr-r-figure); padding: 18px 20px; }
.fig figcaption { margin-top: 10px; font-size: 13.5px; color: var(--rr-dim); }
.fig figcaption b { color: var(--rr-subtle); font-weight: 600; }
.dual-p { display: none; }
.dual svg { display: block; width: 100%; height: auto; }
.dual { container-type: inline-size; }
@container (max-width: 600px) { .dual-w { display: none; } .dual-p { display: block; } }
.grid2 { display: grid; gap: 18px; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 900px) { .two { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); } }
.answer-text > div { margin-bottom: 18px; }
.grid3 { display: grid; gap: 16px; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 900px) { .grid3 { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.card { background: var(--rr-panel); border: 1px solid var(--rr-border); border-radius: var(--rr-r-panel); padding: 16px; min-width: 0; }
.card h3 { margin: 0 0 4px; }
.card .when { font: 500 12px/1.5 var(--rr-mono); color: var(--rr-dim); text-transform: uppercase; }
.kv { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 4px 12px; margin: 12px 0; font-size: 14px; }
.kv dt { color: var(--rr-dim); } .kv dd { margin: 0; color: var(--rr-subtle); }
.hot { color: var(--rr-bad); font-weight: 600; }
pre.log { margin: 8px 0 0; background: #050506; border: 1px solid var(--rr-border); border-radius: 6px; padding: 10px 12px;
  font: 400 12px/1.55 var(--rr-mono); color: var(--rr-subtle); white-space: pre-wrap; overflow-wrap: anywhere; }
pre.log .ahb { color: var(--rr-warn); }
.lbl { font: 500 11.5px/1.4 var(--rr-mono); color: var(--rr-dim); text-transform: uppercase; margin-top: 10px; }
.rule { display: grid; gap: 14px; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 700px) { .rule { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (min-width: 1100px) { .rule { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
.rule .card h3 { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.rule p { margin: 6px 0 0; font-size: 14px; }
.flow { list-style: none; margin: 0; padding: 0; display: grid; gap: 10px; grid-template-columns: minmax(0, 1fr); counter-reset: f; }
@media (min-width: 900px) { .flow { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
.flow li { position: relative; background: var(--rr-panel); border: 1px solid var(--rr-border-strong); border-radius: 8px; padding: 14px; }
.flow li b { display: block; color: var(--rr-fg); font: 600 13px/1.35 var(--rr-mono); text-transform: uppercase; margin-bottom: 6px; }
.flow li code { color: var(--rr-api); }
.flow li.end { border-color: var(--rr-bad); }
.flow li + li::before { content: "↓"; position: absolute; top: -17px; left: 22px; color: var(--rr-dim); font-size: 14px; }
@media (min-width: 900px) { .flow li + li::before { content: "→"; top: 40%; left: -13px; } }
.tablewrap { overflow-x: auto; }
table.stack td:first-child { color: var(--rr-fg); white-space: nowrap; }
table.stack td { vertical-align: top; font-size: 14px; }
table.stack td.ver { font-family: var(--rr-mono); font-size: 12.5px; overflow-wrap: anywhere; }
@media (max-width: 700px) {
  table.stack thead { display: none; }
  table.stack tr { display: block; border-bottom: 1px solid var(--rr-border-strong); padding: 8px 0; }
  table.stack td { display: block; border: 0; padding: 3px 4px; }
  table.stack td::before { content: attr(data-h); display: block; font: 500 11px/1.4 var(--rr-mono); color: var(--rr-dim); text-transform: uppercase; }
}
.hyp { counter-reset: h; list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 800px) { .hyp { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.hyp li { background: var(--rr-panel); border: 1px dashed var(--rr-border-strong); border-radius: 8px; padding: 12px 14px; font-size: 14px; }
.hyp li b { color: var(--rr-fg); }
.nyi { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border: 1px dashed var(--rr-warn); border-radius: 999px;
  color: var(--rr-warn); font: 600 12px/1.3 var(--rr-mono); text-transform: uppercase; margin: 0 0 14px; }
.wa { position: relative; background: #0b1410; border: 1px solid #1f3a2c; border-radius: 10px; padding: 16px; }
.wa pre { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; font: 450 14.5px/1.55 var(--rr-sans); color: var(--rr-fg); }
.copy { display: inline-flex; align-items: center; gap: 8px; min-height: 44px; padding: 0 16px; margin: 0 0 12px; border-radius: 2px;
  border: 1px solid var(--rr-fg); background: var(--rr-fg); color: #000; font: 600 13px/1 var(--rr-mono); text-transform: uppercase; cursor: pointer; }
.files { list-style: none; padding: 0; margin: 12px 0 0; display: grid; gap: 8px; }
.files a { display: grid; grid-template-columns: 20px minmax(0, 1fr); gap: 2px 10px; align-items: center; min-height: 44px; padding: 8px 12px; border: 1px solid var(--rr-border-strong);
  border-radius: 8px; text-decoration: none; }
.files a span { grid-column: 2; color: var(--rr-dim); font-size: 13px; }
.files a code { color: var(--rr-fg); }
.steps { margin: 0; padding-left: 20px; } .steps li { margin: 6px 0; }
details { margin-top: 14px; border-top: 1px solid var(--rr-border); }
details summary { min-height: 44px; display: flex; align-items: center; cursor: pointer; color: var(--rr-subtle); font: 500 13px var(--rr-mono); text-transform: uppercase; }
.aha { margin-top: 14px; }
.paths { list-style: none; margin: 0; padding: 0; display: grid; gap: 12px; grid-template-columns: minmax(0, 1fr); }
@media (min-width: 760px) { .paths { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (min-width: 1100px) { .paths { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.paths li { background: var(--rr-panel); border: 1px solid var(--rr-border-strong); border-radius: 8px; padding: 14px; font-size: 14px; }
.paths li.best { border-color: var(--rr-good); }
.paths li.no { border-style: dashed; }
.paths h3 { font: 600 14px/1.35 var(--rr-mono); text-transform: uppercase; margin: 8px 0 6px; }
.paths p { margin: 4px 0 0; }
.paths code { color: var(--rr-api); overflow-wrap: anywhere; }
.rank { margin: 0; padding-left: 22px; } .rank li { margin: 8px 0; } .rank li b { color: var(--rr-fg); }
.rank code, .rr-callout code { overflow-wrap: anywhere; }
.src { font-size: 13px; columns: 2 320px; padding-left: 18px; } .src li { margin: 4px 0; break-inside: avoid; }
"""


def card_hang(n, when, what, kv, logtitle, log, note=""):
    rows = "".join(f"<dt>{e(k)}</dt><dd>{v}</dd>" for k, v in kv)
    logh = e(log).replace("CP: AHB bus error", '<span class="ahb">CP: AHB bus error</span>')
    return (f'<article class="card"><h3>Hang {n}</h3><div class="when">{when}</div><p style="margin:8px 0 0">{what}</p>'
            f'<dl class="kv">{rows}</dl><div class="lbl">{logtitle}</div><pre class="log">{logh}</pre>{note}</article>')


hang_cards = "".join([
    card_hang(1, "Dec 14 21:19 Central · Dec 15 11:19 robot",
              "First run of a new 14 MB NPU model (LAS2-M 544×448), started right after the copy.",
              [("CPU / GPU / NPU", "~95 / ~84 °C / not logged"), ("Freeze after start", "unknown, &lt; 30 s"),
               ("Memory", "not logged"), ("Kernel log", "none (logger not yet running)")],
              "Root-written status log (every 30 s)", "[2026-12-15 11:18:29]\n[2026-12-15 11:18:59]   <- last stamp\n(11:19:29 never written)"),
    card_hang(2, "Dec 14 22:47 Central · Dec 15 12:47 robot",
              "NPU burst 768×640 + GPU SLAM + CPU resize, started together right after a clean 10-frame NPU probe.",
              [("CPU / GPU / NPU", "94.7 / 84.4 °C / not logged"), ("Freeze after start", "≈ 10–12 s"),
               ("Memory free", "8.56 GB"), ("Wi-Fi errors", "0")],
              "Kernel log, last lines (robot clock)", kmsg2),
    card_hang(3, "Dec 15 09:22 Central · Dec 15 23:22 robot",
              "NPU only, 448×352 (8.7 MB), burst profile. The same model ran 10 frames cleanly 90 s earlier.",
              [("CPU / GPU / NPU", f'{hang3_start[1]} / {hang3_start[2]} / <span class="hot">{hang3_start[3]} °C</span>'),
               ("Freeze after start", '<span class="hot">≈ 1 s</span>'), ("Memory free", "8.72 GB"), ("Wi-Fi errors", "0")],
              "Program output, then nothing", out3.split("\n", 1)[1]),
])

stack_rows = [
    ("Booster firmware", "1.8.0.9-release-02011-2026-09-14-global (installed 2026-09-19)", "V1.9 (2026-12-09); also 1.8.1, 1.8.4", "Notes list camera sync, CAN-bus and video-stream fixes. No kernel, GPU, NPU or freeze fix listed. Unknown whether the OTA updates the kernel."),
    ("System image", "2026_01_23, Ubuntu 22.04.2 LTS", "—", "Stayed 2026_01_23 through the 1.5 → 1.8 update."),
    ("Kernel", "5.15.153-qki-consolidate-android13-8-g412c9682f705-dirty, built 2025-10-29", "Booster owns it", "We cannot change it (no root, and we must not)."),
    ("NPU runtime (QNN / HTP)", "libQnnHtp.so v2.28.0.241029232508; libQnnHtpV73Skel.so 2.28.0; qirp-sdk 2.0.0", "QAIRT 2.37 (stable), 2.42 (AI Hub)", "Listed v73 fixes are accuracy and speed, not hangs. The DSP side (skel, adsprpc) comes with the image."),
    ("FastRPC / cDSP", "adsprpc 13.0-r1; frpc_adsprpc, cdsp_loader, cdsprm modules", "unknown", "The path every NPU run starts through. Prime suspect."),
    ("GPU user driver (Vulkan)", "libvulkan_adreno.so, Driver Build 718171c32e (2024-01-02), ICD API 1.1.128", "unknown", "Source of the harmless AHB lines; used by slam-rs only."),
    ("GPU kernel driver + firmware", "msm_kgsl (Adreno740v2); a740_sqe.fw, gmu_gen70200.bin", "—", "Two boot-time warnings: thermal_zone WARN at 16 s, msm_adreno_tz -71 at 48 s."),
    ("Qualcomm robotics SDK", "qirp-sdk 2.0.0", "QIR SDK 2.7.0 (June 2026)", "Its notes do not list QCS8550."),
]
stack_html = "".join(
    f'<tr><td data-h="Layer">{e(a)}</td><td class="ver" data-h="On the K1">{e(b)}</td><td data-h="Newest found">{e(c)}</td><td data-h="Notes">{e(d)}</td></tr>'
    for a, b, c, d in stack_rows)

files_html = "".join(
    f'<li><a href="k1-hang-deep-dive-media/{f}" download>{ICON_FILE}<code>{f}</code><span>{e(d)} · {(MEDIA / f).stat().st_size / 1024:.1f} KB</span></a></li>'
    for f, d in ATTACH)

body = f"""
{wip}
<p class="kick">Booster K1 · Qualcomm QCS8550 · evidence from 2026-12-14/15</p>
<h1>Why the K1 freezes</h1>
<hr class="rr-brand-rule">
<p class="lead">Three hard freezes in two days. Each came seconds after an NPU (Hexagon HTP) run started. This page shows the evidence, what we ruled out, and what we ask Booster.</p>
<nav class="toc" aria-label="Sections"><a href="#timeline">Timeline</a><a href="#ruled-out">Ruled out</a><a href="#no-reboot">No reboot</a><a href="#stack">Software stack</a><a href="#healthy">What works</a><a href="#gpu-lane">GPU vs CPU lane</a><a href="#debug">Debug access</a><a href="#fix">Fix experiments</a><a href="#ask">Ask Booster</a></nav>

<section id="answer" aria-labelledby="h-answer">
<h2 id="h-answer">The answer</h2>
<div class="answer">
<div class="answer-text"><div>
<p class="verdict">The SoC freezes silently, within seconds of an NPU session starting: about 3 times in 25–30 NPU runs. Heat and memory are not the cause.</p>
<div class="rr-callout fix"><b style="color:var(--rr-fg)">What would fix it:</b> a newer BSP / FastRPC / cDSP build from Booster, or a known setting. Until then, no NPU runs on the K1 without Pablo's go.</div>
</div>
<ul class="sure">
<li><span class="tag g">Sure</span><span>It is a full SoC freeze, not a Wi-Fi drop: the root-written status log on local disk stops too.</span></li>
<li><span class="tag g">Sure</span><span>Not a thermal trip: hang 3 came at NPU 69 °C, while good runs reached 92 °C.</span></li>
<li><span class="tag g">Sure</span><span>Not memory: 8.6–8.7 GB free at every freeze, no OOM line.</span></li>
<li><span class="tag w">Likely</span><span>The trigger is the NPU start path (FastRPC / cDSP driver or firmware, or the "burst" power vote). All 3 freezes, 0 in 12 GPU/CPU-only runs today.</span></li>
<li><span class="tag d">Unknown</span><span>Which part fails. That needs a ramdump, a serial console, or Booster.</span></li>
</ul>
</div>
<figure class="fig viz" data-zoom aria-label="Timeline of the three hangs">
{both(timeline_svg(False), timeline_svg(True), "Timeline of the three hangs, seconds after the run started")}
<figcaption><b>How to read:</b> one row per hang, x = seconds after our run started. Green dot = last sign of life, red X = a log line that never came, red band = when the SoC froze, yellow = the harmless GPU AHB lines.</figcaption>
</figure>
</div>
</section>

<section id="timeline" aria-labelledby="h-tl">
<h2 id="h-tl">Three hangs, one by one</h2>
<p class="sub">Robot clock = US Central + 14 h. Each card ends with the last real log lines before the silence.</p>
<div class="grid3">{hang_cards}</div>
<details><summary>Where these lines come from</summary>
<p>Logger: a user-level loop on the K1 that appends <code>journalctl -k</code> and a 2–4 s state sample (temperatures, memory, Wi-Fi) to <code>~/k1diag/</code>; copied after each power cycle with sha256 checks. Status log: <code>/var/log/booster/booster_shell/service_status.log</code> (root, every 30 s). Repo: <code>logs/k1diag_night_2026-12-14/</code>, <code>logs/k1diag_hang3_2026-12-15/</code>, <code>logs/k1_phase2_2026-12-15/</code>, commits 49ca4f7a0, f8d2fdc8d, d698fa978.</p>
<div class="lbl">Logger, last samples before hang 2</div><pre class="log">{e(st2)}</pre>
<div class="lbl">Logger, last samples before hang 3</div><pre class="log">{e(st3txt)}</pre>
<div class="lbl">Hang 3, last kernel lines (routine Wi-Fi scans)</div><pre class="log">{e(kmsg3)}</pre>
</details>
</section>

<section id="ruled-out" aria-labelledby="h-ro">
<h2 id="h-ro">What it is not</h2>
<p class="sub">Temperature at each freeze against runs that finished fine.</p>
<div class="grid2">
<figure class="fig viz" data-zoom aria-label="Temperatures at the hangs and at good runs">
{both(temps_svg(False), temps_svg(True), "Temperature at each hang and at runs that completed, against the slow-down trip points")}
<figcaption><b>How to read:</b> red rows = freezes, green rows = runs that completed. Circle = CPU, square = GPU, diamond = NPU (°C). Yellow dashed lines = the first (passive) trip points. The good runs were as hot or hotter.</figcaption>
</figure>
<figure class="fig viz" data-zoom aria-label="NPU temperature during burst runs">
{both(nsp_svg(False), nsp_svg(True), "NPU temperature during three completed burst runs and the hang-3 start")}
<figcaption><b>How to read:</b> NPU temperature each second of the burst runs that completed today (coloured lines). Hang 3 froze at its very start (red X), at {hang3_start[3]} °C.</figcaption>
</figure>
</div>
<div class="rule" style="margin-top:18px">
<article class="card"><h3><span class="tag g">Ruled out</span> Heat</h3><p>Hang 3 at NPU 69 °C; good runs at 92 °C. No trip below 95 °C (GPU, NPU) or 108 °C (CPU). A thermal shutdown would power off or reboot, not hang for 10 h.</p></article>
<article class="card"><h3><span class="tag g">Ruled out</span> Memory</h3><p>8.56 / 8.72 GB free at the last samples of hangs 2 and 3. No OOM line. Hang 2's run took only 130 MB.</p></article>
<article class="card"><h3><span class="tag g">Ruled out</span> Wi-Fi</h3><p>The status log on the robot's own disk stops too. Wi-Fi rx/tx errors 0, signal −41 to −47 dBm up to the last sample.</p></article>
<article class="card"><h3><span class="tag g">Ruled out</span> GPU</h3><p>Hang 3 had no GPU work at all. Today 12 GPU/CPU SLAM runs passed. The GPU AHB lines also appear in runs that finish.</p></article>
</div>
<div class="grid2" style="margin-top:18px">
<figure class="fig" data-zoom aria-label="AHB lines per minute">
{ahb_chart}
<figcaption><b>How to read:</b> kgsl "CP: AHB bus error" lines per minute on the night of Dec 14. Every GPU SLAM session prints them; the sessions at 11:45–11:53 and 12:39–12:44 finished normally. Known Adreno 740 user-driver quirk, also reported on other QCS8550 devices.</figcaption>
</figure>
<figure class="fig viz" data-zoom aria-label="Hang 3 session temperature trace">
{both(session_svg(False), session_svg(True), "CPU and GPU temperature over the hang-3 session, with our run starts")}
<figcaption><b>How to read:</b> the logger's CPU and GPU maximum (°C) over the 21-minute session of Dec 15 (robot clock). Grey dashes = our five clean NPU runs; red dash = the run that froze. The trace simply ends: no climb, no error.</figcaption>
</figure>
</div>
<p class="aha">The kernel printed nothing before hang 3: no kgsl, adsprpc, fastrpc, cdsp, smmu, Oops, BUG or watchdog line in the whole session. The SoC stopped between two routine lines.</p>
</section>

<section id="no-reboot" aria-labelledby="h-nr">
<h2 id="h-nr">Why it never reboots</h2>
<p class="sub">The kernel is set to panic on errors, and a Qualcomm panic with this dump mode waits for a USB host.</p>
<figure class="fig viz" aria-label="Why the K1 does not reboot after a freeze">
<ol class="flow">
<li class="m-land" style="--i:0"><b>1 · Fault at NPU start</b>A bus or DSP lockup, or a kernel panic. Neither leaves a line on disk.</li>
<li class="m-land" style="--i:1"><b>2 · Panic settings</b><code>panic_on_oops=1</code>, <code>softlockup_panic=1</code>, <code>panic_on_rcu_stall=1</code>: a hang turns into a panic.</li>
<li class="m-land" style="--i:2"><b>3 · Reboot is replaced</b><code>panic=-1</code> means "reboot at once", but <code>dload_mode = full</code> sends a Qualcomm SoC to download (ramdump) mode instead.</li>
<li class="m-land end" style="--i:3"><b>4 · Waits for a USB host</b>No ping, no reboot. It waits until a power cycle (hang 2: 10 h).</li>
</ol>
<figcaption><b>How to read:</b> the likely path from fault to a robot that looks dead. Steps 2–3 are settings we read on the K1; step 1 we cannot see without root or the ramdump. No <code>/dev/watchdog</code> is visible to us, and pstore is not readable.</figcaption>
</figure>
<p class="aha">Good news inside the bad: a full ramdump is probably waiting each time. Booster can tell us how to collect it (USB in download mode), or how to set <code>dload_mode</code> to mini/off so the robot reboots.</p>
</section>

<section id="stack" aria-labelledby="h-st">
<h2 id="h-st">The software stack</h2>
<p class="sub">Read on the K1 without root on Dec 15. Newer versions from Booster's and Qualcomm's public notes.</p>
<div class="tablewrap"><table class="rr-table stack"><thead><tr><th>Layer</th><th>On the K1</th><th>Newest found</th><th>Notes</th></tr></thead><tbody>{stack_html}</tbody></table></div>
<details><summary>Kernel settings and thermal trip points</summary>
<pre class="log">panic=-1 panic_on_oops=1 softlockup_panic=1 hung_task_panic=0 panic_on_warn=0
kernel.panic_on_rcu_stall=1 (command line)
/sys/kernel/dload/dload_mode = "DLOAD dump type: full"
no /dev/watchdog visible; /sys/fs/pstore: permission denied; journal keeps one boot
trips: cpu-1-* 108/110/115/125 C, cpu-0-* 110/112/115/125 C, gpuss-*/nspss-* 95/115/125 C, ddr 90/115 C</pre>
</details>
</section>

<section id="healthy" aria-labelledby="h-ok">
<h2 id="h-ok">What still works</h2>
<p class="sub">Apart from the freeze at NPU start, the hardware behaves well.</p>
<div class="grid2">
<figure class="fig" data-zoom aria-label="slam-rs before and after on the K1">
{slam_chart}
<figcaption><b>How to read:</b> today's 12 SLAM runs on the K1 (3 per bar), grey = before, blue = after our 2× change. All 12: 645 of 646 frames tracked, 0 resets, 0 errors, peak CPU 95.0 °C, and bit-identical drift before vs after.</figcaption>
</figure>
<figure class="fig" data-zoom aria-label="Stereo fps on the K1 NPU">
{fps_chart}
<figcaption><b>How to read:</b> stereo depth runs on the K1 NPU that completed, frames per second end to end (numbers = task logs). Three ran at 60 fps next to GPU SLAM; the live-camera run kept 902 of 902 frames.</figcaption>
</figure>
</div>
<figure class="fig" style="margin-top:18px">
<img src="k1-hang-deep-dive-media/k1-depth-544-htp-vs-5090.webp" data-full="k1-hang-deep-dive-media/k1-depth-544-htp-vs-5090.png" alt="K1 NPU depth output next to the RTX 5090 reference" width="1600" height="420" loading="lazy">
<figcaption><b>How to read:</b> left to right: K1 left camera frame 150; depth from the RTX 5090 (FP32 reference); depth computed on the K1 NPU (544×448, 8-bit); their difference (dark = equal). The NPU output is real and accurate when the run does not freeze.</figcaption>
</figure>
</section>

<section id="gpu-lane" aria-labelledby="h-gl">
<h2 id="h-gl">GPU lane slower than CPU lane</h2>
<p class="nyi">{ICON_PROGRESS} Not investigated yet — next step</p>
<div class="grid2">
<figure class="fig" data-zoom aria-label="CPU lane vs Adreno lane Hz">
{lane_chart}
<figcaption><b>How to read:</b> slam-rs frames per second on the K1, grey = CPU lane (cores 3,6,7), blue = Adreno 740 lane; same build, same clip, mean of 3 runs. After the 2× change the CPU lane is 1.44× faster than the GPU lane.</figcaption>
</figure>
<figure class="fig" data-zoom aria-label="CPU lane vs Adreno lane p50 p95">
{lane_p_chart}
<figcaption><b>How to read:</b> per-frame track time after the change (median of 3 runs), grey = CPU lane, blue = Adreno lane. Lower is better.</figcaption>
</figure>
</div>
<p class="sub" style="margin-top:16px">Hypotheses only. Nothing below was tested.</p>
<ol class="hyp">
<li><b>Dispatch and sync per frame.</b> Each frame waits for GPU submits and fences; at ~1–2 ms per frame that fixed cost may dominate.</li>
<li><b>Small workloads.</b> The work for one stereo frame (track a few hundred features) may be too small to fill the Adreno 740.</li>
<li><b>The headless shim.</b> Our <code>libadreno_headless_shim.so</code> may add a cost per call or force a slow path.</li>
<li><b>The 2024 driver.</b> The Vulkan user driver is from 2024-01-02 (build 718171c32e); newer drivers may submit faster.</li>
<li><b>Big-core pinning.</b> Cores 3,6,7 include the fast core 7. The CPU lane uses it for compute, the GPU lane mostly for waiting.</li>
</ol>
</section>

<section id="debug" aria-labelledby="h-dbg">
<h2 id="h-dbg">Debug access: can we catch the freeze?</h2>
<p class="sub">Read-only probe of the K1 on Dec 15, plus public Booster and Qualcomm documents.</p>
<div class="rr-callout"><b style="color:var(--rr-fg)">Answer:</b> probably yes, but every useful path needs Booster's help or opening the robot. In software the board has a serial console (<code>ttyMSM0</code>, 115200 8N1, login prompt) and a USB-C port in device mode with Qualcomm's debug USB (ADB, DIAG, and the ramdump port after a crash). No public K1 document shows either connector. Netconsole is not in this kernel.</div>
<figure class="fig viz" style="margin-top:18px" aria-label="Debug paths on the K1 and their status">
<ul class="paths">
<li class="best m-land" style="--i:0"><span class="tag w">Exists · connector unknown</span><h3>USB-C device port</h3><p>Type-C <code>port0</code> in device/sink role, nothing attached. Gadget <code>05c6:901d</code> "QCS_KALAMAP-HDK" with ADB and DIAG; <code>adbd</code> and <code>diag-router</code> run.</p><p>After a crash in download mode a PC would see <code>05c6:900e</code> and could pull the full ramdump (QDL or PCAT).</p></li>
<li class="m-land" style="--i:1"><span class="tag w">Exists · pads unknown</span><h3>Debug UART</h3><p><code>console=ttyMSM0,115200n8</code>, <code>earlycon=qcom_geni,0x00a9C000</code>, and <code>agetty</code> on it. This would print the panic text live.</p><p>Probably test pads or a header inside the torso, at 1.8 V logic (Qualcomm I/O level, to confirm).</p></li>
<li class="m-land" style="--i:2"><span class="tag w">Exists · needs a warm reboot</span><h3>pstore / ramoops</h3><p><code>ramoops_region</code> is reserved and <code>PSTORE_RAM</code> + <code>PSTORE_CONSOLE</code> are on. It keeps the last console log across a warm reset only; our power cycles erase it. Reading it needs root.</p></li>
<li class="m-land" style="--i:3"><span class="tag w">Off · root needed</span><h3>EUD (USB debugger)</h3><p>Qualcomm's on-chip USB debug hub is loaded (<code>msm-eud</code>) but disabled (<code>eud.enable=0</code>). It shares the USB-C port.</p></li>
<li class="no m-land" style="--i:4"><span class="tag b">Not possible</span><h3>Netconsole</h3><p><code># CONFIG_NETCONSOLE is not set</code> and there is no module. Sending kernel messages over Ethernet needs a new kernel from Booster.</p></li>
<li class="no m-land" style="--i:5"><span class="tag d">Have it · too slow</span><h3>Our logger, booster-cli log</h3><p>The 2–4 s logger over Wi-Fi caught nothing. <code>booster-cli log</code> exists (Booster's log zip) but keeps only the current boot; not run.</p></li>
</ul>
<figcaption><b>How to read:</b> one card per way to see the freeze. Green outline = best first step. Yellow = present but needs a connector, a warm reboot or root; red = not possible; grey = what we already use.</figcaption>
</figure>
<p class="aha">The crash path is already armed: <code>download_mode=1</code>, <code>dload_mode=full</code>, <code>enable_dump_collection=1</code>, an apps watchdog (<code>apps_wdog_bark</code>) and <code>core_hang_detect</code>. A PC on the USB-C port at the moment of a freeze is probably all it takes to get a full ramdump.</p>
<h3 style="margin-top:32px">What Pablo should connect, in order</h3>
<ol class="rank">
<li><b>A USB-C cable to a Linux PC</b>, if Booster confirms an external USB-C port on the main board. Check <code>adb devices</code> before a run. After a freeze, <code>lsusb</code>: <code>05c6:900e</code> = ramdump mode (collect with QDL or PCAT), <code>05c6:9008</code> = EDL, <code>05c6:901d</code> = still running.</li>
<li><b>A 1.8 V USB-UART adapter</b> on the debug UART pads, 115200 8N1, only if Booster shows where they are. Log it on the PC during the run; it shows the last kernel lines and any panic.</li>
<li><b>Ask Booster</b> for <code>dload_mode</code> mini or off (or <code>download_mode=0</code>) so a panic reboots warm; then pstore keeps the console log, and root reads <code>/sys/fs/pstore</code>.</li>
<li><b>Then force it</b>, only with Pablo's go: the HTP burst replay that froze before (about 1 in 10 sessions), capture path connected first.</li>
</ol>
<details><summary>The probe lines behind this section</summary>
<pre class="log">console=ttyMSM0,115200n8 earlycon=qcom_geni,0x00a9C000 qcom_geni_serial.con_enabled=1
/dev/ttyMSM0 (root tty), agetty --keep-baud 115200 ttyMSM0 vt220
a9c000.qcom,qup_uart = ttyMSM0 console; 898000.qcom,qup_uart = ttyHS0 (Bluetooth)
model "Qualcomm Technologies, Inc. Kalamap QCS8550 DK", soc0 machine=QCS_KALAMAP hw_platform=HDK
/sys/class/udc/a600000.dwc3 state=not attached, gadget g1 05c6:901d "QCOM / QCS_KALAMAP-HDK"
typec port0 data_role=host [device] power_role=source [sink]
processes: /sbin/adbd (user adb), /usr/bin/diag-router, /usr/bin/usbd
dload_mode "DLOAD dump type: full", qcom_dload_mode.download_mode=1, emmc_dload=0
qcom_ramdump.enable_dump_collection=1, core_hang_detect.enable=1, eud.enable=0
panic=-1 panic_on_oops=1 softlockup_panic=1 hung_task_panic=0 sysrq=176
reserved-memory: mem_dump_region, ramoops_region; CONFIG_PSTORE_RAM=y, CONFIG_PSTORE_CONSOLE=y
# CONFIG_NETCONSOLE is not set (no module); CONFIG_MAGIC_SYSRQ_SERIAL=y
host USB: RTL8153 Ethernet (usbeth), WCH USB serial (ttyACM0), C-Media audio
eth0 192.168.13.102/24 (the Orin manual's wired port is 192.168.10.102)
/usr/local/bin/booster-cli: "log: Extract robot logs", "upload_log: Upload robot log"</pre>
<p>Full output: <code>logs/k1_debug_access_2026-12-15/probe.txt</code>. Nothing was written on the K1, nothing was run as root, and no HTP or GPU work ran.</p>
</details>
<details><summary>Sources</summary>
<ul class="src">
<li><a href="https://docs.booster.tech/docs/product-manual/k1/getting-started/specifications/">Booster K1 specifications</a>: Gigabit Ethernet, Wi-Fi, power and 3 buttons; no USB, UART or debug port listed.</li>
<li><a href="https://funduinoshop.com/media/pdf/66/1f/7a/Booster-K1-Instruction-Manual-V1-0-Feishu-Docs.pdf">K1 Instruction Manual V1.0</a> (Jetson Orin NX version): Ethernet 192.168.10.102, power button, no debug port.</li>
<li><a href="https://www.roboticscenter.ai/hardware/booster-k1/setup">K1 setup guide (Robotics Center)</a>: <code>booster-cli log -st … -et … -o …</code>.</li>
<li><a href="https://docs.qualcomm.com/doc/80-80022-12/topic/collect_and_parse_ram_dumps.html">Qualcomm Linux Debug Guide: collect and parse RAM dump</a>: download mode, PID 900E, QDL or PCAT.</li>
<li><a href="https://docs.qualcomm.com/bundle/publicresource/topics/80-70018-254/flash_images.html">Qualcomm Linux Build Guide: flash images</a>: EDL = <code>05c6:9008</code>, entered by <code>adb reboot edl</code> or a board switch.</li>
<li><a href="https://lists.infradead.org/pipermail/linux-arm-kernel/2023-September/864952.html">Qualcomm minidump guide (kernel patch)</a>: <code>download_mode</code> full / mini.</li>
<li><a href="https://mjmwired.net/kernel/Documentation/ABI/testing/sysfs-driver-eud">Kernel ABI: sysfs-driver-eud</a>: EUD enable through sysfs.</li>
<li><a href="http://www.mail-archive.com/u-boot@lists.denx.de/msg581052.html">U-Boot sm8550 defconfig</a>: debug UART base <code>0xa9c000</code> (GENI), the same address as the K1 console.</li>
</ul>
</details>
</section>

<section id="fix" aria-labelledby="h-fix">
<h2 id="h-fix">Fix experiments: paused by Pablo</h2>
<p class="sub">Dec 15, 14:47–14:49 US Central (dl-server clock). Robot sitting, inference only. Paused before a hang so nobody has to power-cycle it.</p>
<div class="rr-callout"><b style="color:var(--rr-fg)">Result so far:</b> 10 of 30 burst sessions in batch B0, 0 hangs. That is no evidence yet: at the old rate of about 1 hang in 27 sessions, 10 clean sessions in a row happen about 69 % of the time. No batch with a change (B1–B3) has run.</div>
<figure class="fig" style="margin-top:18px" aria-label="B0 sessions: 10 run without a hang, 20 not run">
<ol class="sessions">
<li class="ok" aria-label="session 1: no hang, CPU peak 95.0 °C, NSP peak 76.8 °C"><b>1</b><span>95°</span></li>
<li class="ok" aria-label="session 2: no hang, CPU peak 91.9 °C, NSP peak 77.6 °C"><b>2</b><span>92°</span></li>
<li class="ok" aria-label="session 3: no hang, CPU peak 94.3 °C, NSP peak 77.2 °C"><b>3</b><span>94°</span></li>
<li class="ok" aria-label="session 4: no hang, CPU peak 94.7 °C, NSP peak 77.2 °C"><b>4</b><span>95°</span></li>
<li class="ok" aria-label="session 5: no hang, CPU peak 93.5 °C, NSP peak 77.2 °C"><b>5</b><span>94°</span></li>
<li class="ok" aria-label="session 6: no hang, CPU peak 94.3 °C, NSP peak 77.2 °C"><b>6</b><span>94°</span></li>
<li class="ok" aria-label="session 7: no hang, CPU peak 94.7 °C, NSP peak 77.2 °C"><b>7</b><span>95°</span></li>
<li class="ok" aria-label="session 8: no hang, CPU peak 95.0 °C, NSP peak 77.6 °C"><b>8</b><span>95°</span></li>
<li class="ok" aria-label="session 9: no hang, CPU peak 95.0 °C, NSP peak 78.0 °C"><b>9</b><span>95°</span></li>
<li class="ok" aria-label="session 10: no hang, CPU peak 94.7 °C, NSP peak 77.6 °C"><b>10</b><span>95°</span></li>
<li class="nr" aria-label="session 11: not run"><b>11</b><span>–</span></li>
<li class="nr" aria-label="session 12: not run"><b>12</b><span>–</span></li>
<li class="nr" aria-label="session 13: not run"><b>13</b><span>–</span></li>
<li class="nr" aria-label="session 14: not run"><b>14</b><span>–</span></li>
<li class="nr" aria-label="session 15: not run"><b>15</b><span>–</span></li>
<li class="nr" aria-label="session 16: not run"><b>16</b><span>–</span></li>
<li class="nr" aria-label="session 17: not run"><b>17</b><span>–</span></li>
<li class="nr" aria-label="session 18: not run"><b>18</b><span>–</span></li>
<li class="nr" aria-label="session 19: not run"><b>19</b><span>–</span></li>
<li class="nr" aria-label="session 20: not run"><b>20</b><span>–</span></li>
<li class="nr" aria-label="session 21: not run"><b>21</b><span>–</span></li>
<li class="nr" aria-label="session 22: not run"><b>22</b><span>–</span></li>
<li class="nr" aria-label="session 23: not run"><b>23</b><span>–</span></li>
<li class="nr" aria-label="session 24: not run"><b>24</b><span>–</span></li>
<li class="nr" aria-label="session 25: not run"><b>25</b><span>–</span></li>
<li class="nr" aria-label="session 26: not run"><b>26</b><span>–</span></li>
<li class="nr" aria-label="session 27: not run"><b>27</b><span>–</span></li>
<li class="nr" aria-label="session 28: not run"><b>28</b><span>–</span></li>
<li class="nr" aria-label="session 29: not run"><b>29</b><span>–</span></li>
<li class="nr" aria-label="session 30: not run"><b>30</b><span>–</span></li>
</ol>
<figcaption><b>How to read:</b> one cell per planned B0 session (burst power vote, 10 frames, 5 s gap). Green = ran, no hang; the number under it is the CPU peak in °C (the robot idles at 91–92 °C while sitting; abort at 97 °C). Grey = not run. NSP peaked at 76.8–78.0 °C, inference p50 7.51–7.59 ms.</figcaption>
</figure>
<div class="tablewrap"><table class="rr-table"><thead><tr><th>Batch</th><th>Change</th><th>Sessions</th><th>Hangs</th><th>Status</th></tr></thead><tbody>
<tr><td>B0</td><td>none (burst, as before) + kernel debug on</td><td>10 / 30</td><td>0</td><td>paused by Pablo</td></tr>
<tr><td>B1</td><td>balanced power profile (DCVS on)</td><td>0</td><td>–</td><td>not run</td></tr>
<tr><td>B2</td><td>no power vote (<code>--perf-profile none</code>)</td><td>0</td><td>–</td><td>not run</td></tr>
<tr><td>B3</td><td>high (TURBO), only if B1 or B2 stops the hang</td><td>0</td><td>–</td><td>not run</td></tr>
</tbody></table></div>
<details><summary>Method and what was restored</summary>
<p>Root came from Pablo's sudo permission. During B0: <code>download_mode=0</code> (a panic would reboot warm and keep the console in pstore) and dynamic debug on 58 sites in <code>frpc_adsprpc</code>, <code>cdsprm</code>, <code>cdsp_loader</code>, <code>qcom_sysmon</code> and <code>remoteproc</code>. A healthy session printed no debug line. Both are restored: <code>download_mode=1</code> (dump type full) and dynamic debug back to the boot state (71 sites on, 0 of them FastRPC/cDSP). The logger (1 Hz state, every kernel line, fsync per line) and the batch driver are stopped; the driver was frozen between sessions so no session was cut. Logs: <code>logs/k1_hang_exp_2026-12-15/</code>.</p>
</details>
</section>

<section id="ask" aria-labelledby="h-ask">
<h2 id="h-ask">What we ask Booster</h2>
<p class="sub">Pablo sends this. Plain text for WhatsApp, with three small files.</p>
<div class="grid2 two">
<div>
<button type="button" class="copy" data-copy="wa-text">{ICON_COPY}<span>Copy message</span></button>
<div class="wa"><pre id="wa-text">{e(WHATSAPP)}</pre></div>
</div>
<div>
<div class="lbl" style="margin-top:0">Attachments (also on the NAS: <code>/mnt/nas/ssd-8tb/scratch/k1-booster/</code>)</div>
<ul class="files">{files_html}</ul>
<div class="lbl" style="margin-top:22px">Contacts</div>
<p style="margin:6px 0 0;font-size:14px">software_support@booster.tech · +86 400-865-2028 (Mon–Fri 10:00–19:00 Beijing) · customer service in the Booster app. The longer e-mail draft is in REPORT.md.</p>
</div>
</div>
<h3 style="margin-top:36px">If Booster does not answer</h3>
<p class="sub">One change at a time, only with Pablo's go, kernel log pulled after any power cycle first.</p>
<ol class="steps">
<li><b style="color:var(--rr-fg)">"balanced" instead of "burst"</b> NPU performance profile (or the default). Tests the power-vote theory. Costs some fps.</li>
<li><b style="color:var(--rr-fg)">One long NPU session</b> instead of a new session per run: fewer session starts, fewer chances to freeze.</li>
<li><b style="color:var(--rr-fg)">Collect the ramdump over USB</b> in download mode, if Booster says how. This would show the failing part.</li>
</ol>
</section>
"""

COPY_JS = """
document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
  const txt = document.getElementById(b.dataset.copy).textContent; const s = b.querySelector('span');
  try { await navigator.clipboard.writeText(txt); s.textContent = 'Copied'; }
  catch { const r = document.createRange(); r.selectNodeContents(document.getElementById(b.dataset.copy));
    const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); s.textContent = 'Selected: press Ctrl+C'; }
  setTimeout(() => { s.textContent = 'Copy message'; }, 2500);
}));
"""

css = "".join((SKILL / n).read_text() for n in ("rerun.css", "lightbox.css", "motion.css")) + PAGE_CSS
js = (SKILL / "lightbox.js").read_text() + (SKILL / "motion.js").read_text() + COPY_JS
page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Why the Booster K1 freezes — hang deep dive</title>
<meta name="description" content="Booster K1 (QCS8550) hard freezes at NPU session start: evidence, what is ruled out, software stack, and the questions for Booster.">
<style>{css}.sessions{{list-style:none;display:grid;grid-template-columns:repeat(auto-fill,minmax(44px,1fr));gap:6px;padding:0;margin:0}}.sessions li{{min-height:44px;border-radius:6px;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:12px;line-height:1.2}}.sessions li b{{font-size:13px}}.sessions .ok{{background:#16a34a;color:#000}}.sessions .nr{{border:1px dashed var(--rr-fg-3,#555);color:var(--rr-fg-3,#888)}}
</style></head>
<body><main>{body}</main>
<script>{js}</script></body></html>
"""
(OUT / "k1-hang-deep-dive.html").write_text(page)
print("wrote", OUT / "k1-hang-deep-dive.html", len(page) // 1024, "KB")
