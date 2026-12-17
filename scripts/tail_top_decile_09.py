"""Same quantity as tail_top_decile_chi1.0 in report_values_c100.py, at load 0.9 (main setting, m=20, instances 5001-5100, seeds 31-32).
Top decile of FUNCTIONS by mean duration: F99_top (p99 flow time), AF_top (mean flow time); per instance = mean over seeds; median over instances.
Also counts instances where SEPT/SERPT exceed FIFO and the median/mean per-instance relative change. Times in ms in the csv, reported in s.
Run: nice -n 19 env PYTHONPATH=. python3 scripts/tail_top_decile_09.py"""
import json, numpy as np, pandas as pd
from faasburst import ROOT
C = ROOT / "out/confirm100"
cm = pd.read_csv(C / "main/summary.csv"); d = cm[(cm.m == 20) & cm.policy.isin(["FIFO", "SEPT", "SERPT"]) & cm.condition.isin(["A0", "A3_star"])]
pi = d.groupby(["condition", "policy", "instance"])[["F99_top", "AF_top", "max_waiting"]].mean()
g = pi.groupby(["condition", "policy"]).median()
out = dict(n_instances=int(pi.index.get_level_values("instance").nunique()), units="ms",
           median_over_instances={f"{c}|{p}": {k: float(v) for k, v in r.items()} for (c, p), r in g.iterrows()}, vs_FIFO={})
for c in ("A0", "A3_star"):
    for p in ("SEPT", "SERPT"):
        a = pi.loc[(c, p)]; f = pi.loc[(c, "FIFO")]
        out["vs_FIFO"][f"{c}|{p}"] = dict(n_F99_worse=int((a.F99_top > f.F99_top).sum()), n_AF_worse=int((a.AF_top > f.AF_top).sum()),
            F99_ratio_of_medians=float(g.loc[(c, p), "F99_top"] / g.loc[(c, "FIFO"), "F99_top"]), AF_ratio_of_medians=float(g.loc[(c, p), "AF_top"] / g.loc[(c, "FIFO"), "AF_top"]),
            AF_median_of_instance_ratios=float((a.AF_top / f.AF_top).median()), AF_mean_of_instance_ratios=float((a.AF_top / f.AF_top).mean()))
json.dump(out, open(C / "tail_top_decile_0.9.json", "w"), indent=1); print(json.dumps(out, indent=1))
