"""Relevance margin delta from the pilot: D_i at alpha* for 2 pairs x 2 metrics; delta = max over
combinations of
delta_from_pilot(D, n_main), a conservative choice. Writes delta, delta_per_combo and delta_n_main
into DESIGN_FREEZE.json.
Usage: python scripts/pilot_delta.py [n_main=20]
"""

import json, sys
import pandas as pd
from faasburst import ROOT, analysis as An

fz = ROOT / "DESIGN_FREEZE.json"
df = pd.read_csv(ROOT / "out/pilot/summary.csv")
n_main = int(sys.argv[1]) if len(sys.argv) > 1 else 20
per = {}
for p in An.PAIRS:
    for m in An.METRICS:
        D = An.D_i(df, p, m, "A3_star")
        per[f"{p}|{m}"] = dict(
            delta=float(An.delta_from_pilot(D, n_main)), Dbar_pilot=float(D.mean()), n=int(len(D))
        )
fr = json.load(open(fz))
fr["delta"] = max(v["delta"] for v in per.values())
fr["delta_per_combo"] = per
fr["delta_n_main"] = n_main
json.dump(fr, open(fz, "w"), indent=1)
print(json.dumps(per, indent=1))
print("delta =", fr["delta"])
