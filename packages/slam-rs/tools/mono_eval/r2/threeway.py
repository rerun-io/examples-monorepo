"""threeway.py <r2.jsonl> <results2.jsonl>: previous / hardened / r2 comparison on the 84 runs."""
import json, sys
R = {"r2": {}}
for l in open(sys.argv[2]):
    d = json.loads(l); R.setdefault(d["ver"], {})[d["label"]] = d
for l in open(sys.argv[1]):
    d = json.loads(l); R["r2"][d["label"]] = d
good = [L for L, d in R["prev"].items() if not d["false_tracking"]]
for v in ("prev", "hard", "r2"):
    X = R[v]
    e = {k: sum(1 for d in X.values() if d["fails"][k]) for k in ("E1", "E2", "E3")}
    ft = sum(1 for d in X.values() if d["false_tracking"]); e12 = sum(1 for d in X.values() if d["fails"]["E1"] or d["fails"]["E2"])
    g = sum(X[L]["tracking"] for L in good) / len(good)
    sw = {}
    for p in ("sw07A", "sw07B", "sw01A", "sw01B"):
        ks = [L for L in X if L.startswith(p + "_")]
        sw[p] = (sum(1 for L in ks if X[L]["tracking"] > 0), sum(1 for L in ks if (X[L]["first_tracking_s"] or 99) < 5 and not X[L]["false_tracking"]), sum(1 for L in ks if X[L]["tracking"] > 0 and not X[L]["false_tracking"]))
    a = X["advio"]; f = lambda d, k: d.get(k)
    print(f"{v}: false {ft}/84 (E1/E2 {e12}; E1 {e['E1']} E2 {e['E2']} E3 {e['E3']}) | good-{len(good)} mean trk {g:.3f} | sweeps tracked/honest-first<5s/honest-tracked {sw} | advio first {a['first_tracking_s']} trk {a['tracking']:.3f} | "
          + " ".join(f"{L} ate {f(X[L],'ate')} s {f(X[L],'scale')} trk {X[L]['tracking']:.3f}" for L in ("m07A_s0", "m07B0_s0", "m07B1_s0", "m07B2_s0"))
          + " | m01 s0 A/B first " + " ".join(str(X[L]['first_tracking_s']) + "/" + f"{X[L]['tracking']:.2f}" for L in ("m01A_s0", "m01B_s0"))
          + f" | max push native {max(d['max_push_ms'] for d in X.values()):.1f} ms")
