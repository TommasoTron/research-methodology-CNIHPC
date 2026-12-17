"""Decision rule for the main run: D-bar at alpha*, dose-response (mild, med, star) for 2 pairs x 2 metrics.
Applies the frozen per-combination delta (primary) and the maximum delta (sensitivity) from
DESIGN_FREEZE.json.
Usage: python scripts/tier0_eval.py [input_dir=out/tier0]  -> <input_dir>/decision.json
(replication: out/tier0_rep)
"""

import json, sys
from pathlib import Path
import pandas as pd
from faasburst import ROOT, analysis as An

d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/tier0"
d = d if d.is_absolute() else ROOT / d
fr = json.load(open(ROOT / "DESIGN_FREEZE.json"))
df = pd.read_csv(d / "summary.csv")
Db, dose, grow = {}, {}, {}
for p in An.PAIRS:
    for m in An.METRICS:
        k = (p, m)
        Db[k] = float(An.D_i(df, p, m, "A3_star").mean())
        dose[k] = [float(An.D_i(df, p, m, c).mean()) for c in ("A3_mild", "A3_med", "A3_star")]
        R = An.ratio_table(df, p, m)
        a = R.groupby("condition").abs_diff.mean()
        grow[k] = bool(a["A3_star"] > a["A0"])
dk = {k: fr["delta_per_combo"][f"{k[0]}|{k[1]}"]["delta"] for k in Db}
out = {}
for name, delta in (
    ("per_combo_joint", dk),
    ("delta_max_sensitivity", fr["delta_sensitivity_max"]),
):
    out[name] = dict(result=An.decide(Db, delta, dose, grow))
key = lambda k: f"{k[0]}|{k[1]}"
out["Dbar"] = {key(k): v for k, v in Db.items()}
out["dose"] = {key(k): v for k, v in dose.items()}
out["absdiff_grows"] = {key(k): v for k, v in grow.items()}
out["delta_per_combo"] = {key(k): v for k, v in dk.items()}
json.dump(out, open(d / "decision.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
