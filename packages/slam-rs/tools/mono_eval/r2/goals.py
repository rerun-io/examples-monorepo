"""goals.py <new.jsonl> <ref results2.jsonl>: per-run table (new vs evaluator hard) and goal totals.
Good set (DECISION, the evaluator's 33-run list is not recoverable): runs where 'prev' has false_tracking False in results2.jsonl (30 runs)."""
import json, sys
N = {}
for l in open(sys.argv[1]):
    if l.strip():
        d = json.loads(l); N[d["label"]] = d
R = {}
for l in open(sys.argv[2]):
    if l.strip():
        d = json.loads(l); R[(d["ver"], d["label"])] = d
f = lambda d, k, n=3: ("-" if d is None or d.get(k) is None else (f"{d[k]:.{n}f}" if isinstance(d[k], float) else str(d[k])))
print(f"{'label':10} | new: trk  first   ATE   scale  rst  push  E1 E2 E3 drift | hard: trk first  E")
for L in sorted(N):
    d = N[L]; h = R.get(("hard", L)); e = d["fails"]
    he = "-" if not h else "".join(str(min(h['fails'][k], 9)) for k in ("E1", "E2", "E3"))
    print(f"{L:10} | {d['tracking']:.2f} {f(d,'first_tracking_s',2):>6} {f(d,'ate',4):>7} {f(d,'scale',3):>6} {d['restarts']:3d} {d['max_push_ms']:5.1f} {e['E1']:3d}{e['E2']:3d}{e['E3']:3d} {d['max_still_drift']:.3f} | {f(h,'tracking',2)} {f(h,'first_tracking_s',2):>6} {he}")
ft = [L for L, d in N.items() if d["false_tracking"]]
e12 = [L for L, d in N.items() if d["fails"]["E1"] or d["fails"]["E2"]]
e3 = [L for L, d in N.items() if d["fails"]["E3"]]
print(f"\nFALSE runs {len(ft)}/{len(N)}: E1/E2 {e12}  E3 {e3}")
good = [L for (v, L), d in R.items() if v == "prev" and not d["false_tracking"] and L in N]
if good:
    m = lambda src: sum(src(L)["tracking"] for L in good) / len(good)
    print(f"good runs present {len(good)}: mean trk new {m(lambda L: N[L]):.3f} hard {m(lambda L: R[('hard', L)]):.3f} prev {m(lambda L: R[('prev', L)]):.3f}")
for sw in ("sw07A", "sw07B", "sw01A", "sw01B"):
    ks = [L for L in N if L.startswith(sw + "_")]
    if ks:
        ok = [L for L in ks if N[L]["first_tracking_s"] is not None and N[L]["first_tracking_s"] < 5]
        tr = [L for L in ks if N[L]["tracking"] > 0]
        print(f"{sw}: tracked {len(tr)}/{len(ks)}, first<5s {len(ok)}/{len(ks)}, mean trk {sum(N[L]['tracking'] for L in ks)/len(ks):.3f}")
for L in ("m01A_s0", "m01B_s0", "advio", "m07A_s0", "m07B0_s0"):
    if L in N:
        d = N[L]; print(f"{L}: first {f(d,'first_tracking_s',2)} trk {d['tracking']:.3f} ate {f(d,'ate',4)} scale {f(d,'scale',3)}")
print(f"max push_frame {max(d['max_push_ms'] for d in N.values()):.1f} ms")
