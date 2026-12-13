# Monocular start regression (mono-harden)

Paths are those of the overnight build machine (`/tmp/simplerecon-ios-web/...`); the inputs are the
evaluator's cuts (`mono-eval-a/data`) plus phone-noise calibs made by `mkcal.py`.

- `table.sh <tag> [replay_native]`: the whole table (MGO07 A/B from 0/5/12 s, MGO01 A/B from 0/30/60/90/119/123 s,
  MGO13 B, MGO14 B, static iPhone, stereo fixture), 8 in parallel, one JSON line per run in `runs/<tag>.jsonl`.
- `metrics.py`: status fractions, ATE after SE(3) alignment over Tracking frames, Sim(3) scale, max speed, max |p|,
  `false_tracking` (a Tracking frame with aligned error > 1 m, speed > 5 m/s or a non-finite pose; static clip:
  a Tracking frame > 5 cm from the origin). Ground truth is read here only.
- `summ.py tag...`: compact table. `node1.sh` / `replay_node.mjs`: the same runs through the wasm pkg in node;
  `cmp.py native.csv node.csv`: status equality and position difference.
- `prep_advio.py` + `pathlen.py`: the ADVIO advio-02 iPhone walk (no ground truth): tracking fraction and path length.
