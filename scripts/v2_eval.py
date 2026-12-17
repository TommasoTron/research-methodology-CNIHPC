"""Evaluate the V2 criteria on out/v2/summary.csv (no new simulation runs).
Main: A0' (prescribed). Sensitivity: A0 (fixed counts) and A0' with the stretch floor pmin = 10 ms.
Writes criteria_A0p.json, criteria_A0p_pmin10_sensitivity.json and criteria_A0_sensitivity.json in out/v2/.
"""

import sys, os, json
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from faasburst import analysis as AN

df = pd.read_csv(os.path.join(ROOT, "out", "v2", "summary.csv"))
RUNS = (
    ("A0p", False, "criteria_A0p"),
    ("A0p", True, "criteria_A0p_pmin10_sensitivity"),
    ("A0", False, "criteria_A0_sensitivity"),
)
for cond, pmin10, name in RUNS:
    r = AN.v2_criteria(df, cond, metric_pmin10=pmin10)
    json.dump(r, open(os.path.join(ROOT, "out", "v2", name + ".json"), "w"), indent=1)
    summary = {
        k: (round(v["value"], 5), [round(x, 5) for x in v["ci95"]], v["ok"])
        for k, v in r.items()
        if k.startswith(("c2", "c3"))
    }
    print(name, "all_ok=", r["all_ok"], summary)
