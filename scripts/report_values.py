"""Values quoted in report/main.tex that are not stored elsewhere (clairvoyant-bound D, equity
ratios, robustness D-bar, SEs, peaks).
Recomputes them from out/tier0, out/tier0_rep and out/tier1..3 summary.csv with faasburst.analysis.
Writes out/report_values.json.
Run: nice -n 19 env PYTHONPATH=. .venv/bin/python scripts/report_values.py"""

import json
import numpy as np, pandas as pd
from faasburst import ROOT, analysis as An

fr = json.load(open(ROOT / "DESIGN_FREEZE.json"))
dk = fr["delta_per_combo"]
PM = [("SEPT/FIFO", "AF"), ("SEPT/FIFO", "AS"), ("SERPT/RR-10", "AF"), ("SERPT/RR-10", "AS")]
KEY = lambda p, m: f"{p}|{m}"
f = lambda x: float(x)


def Dstat(df, pair, metric, cond, base="A0"):
    df = df[df.condition.isin([cond, base])]  # not every policy runs in every condition
    D = An.D_i(df, pair, metric, cond, base)
    return dict(
        Dbar=f(D.mean()),
        se=f(D.std(ddof=1) / np.sqrt(len(D))),
        n=int(len(D)),
        n_pos=int((D > 0).sum()),
        n_neg=int((D < 0).sum()),
    )


def geomR(df, pair, metric, cond):
    R = An.ratio_table(df, pair, metric)
    g = R.assign(lR=np.log(R.R)).groupby(["instance", "condition"]).lR.mean().unstack()
    return f(np.exp(g[cond].mean()))


def med(df, pol, metric, cond, q=None):
    d = df[(df.policy == pol) & (df.condition == cond)]
    if q is not None:
        d = d[d.quantum == q]
    return f(d[metric].median())


out = {}
for name in ("tier0", "tier0_rep"):
    df = pd.read_csv(ROOT / f"out/{name}/summary.csv")
    o = {}
    main = df[(df.chi == 0.9)]
    o["main"] = {}
    for p, m in PM:
        s = Dstat(df, p, m, "A3_star")
        s["R_A0"] = geomR(df, p, m, "A0")
        s["R_A3star"] = geomR(df, p, m, "A3_star")
        s["delta"] = dk[KEY(p, m)]["delta"]
        s["margin_over_delta_in_se"] = (abs(s["Dbar"]) - s["delta"]) / s["se"]
        o["main"][KEY(p, m)] = s
    o["delta_if_sd_from_this_run"] = {
        k: 2 * v["se"] for k, v in o["main"].items()
    }  # 2 sd/sqrt(20) = 2 SE, post hoc comparison only
    o["dose"] = {
        KEY(p, m): {c: Dstat(df, p, m, c) for c in ("A3_mild", "A3_med", "A3_star", "A3_stress")}
        for p, m in PM
    }
    rob = {}
    for p, m in PM:
        r = {c: Dstat(df, p, m, c) for c in ("R1_star", "R2_star", "A1_star")}
        r["chilow"] = Dstat(df, p, m, "A3_star_chilow", "A0_chilow")
        rob[KEY(p, m)] = r
    rob["SERPT/RR-100|AF"] = Dstat(df, ("SERPT", "RR-100"), "AF", "A3_star")
    rob["SERPT/RR-100|AS"] = Dstat(df, ("SERPT", "RR-100"), "AS", "A3_star")
    rob["SEPT/FIFO|AS_pmin10"] = Dstat(df, "SEPT/FIFO", "AS_pmin10", "A3_star")
    rob["SERPT/RR-10|AS_pmin10"] = Dstat(df, "SERPT/RR-10", "AS_pmin10", "A3_star")
    o["robustness"] = rob
    o["clairvoyant"] = {
        f"{a}/{b}|{m}": Dstat(df, (a, b), m, "A3_star")
        for a, b in (("SPT", "FIFO"), ("SRPT", "RR-10"))
        for m in ("AF", "AS")
    }
    eq = An.equity_table(df)
    o["equity"] = {
        f"{c}|{p}": dict(AF_top_ratio=f(r.AF_top_ratio), F99_top_ratio=f(r.F99_top_ratio))
        for (c, p), r in eq.iterrows()
        if c in ("A0", "A3_star")
    }
    o["abs_median_chi0.9"] = {
        f"{c}|{p}": dict(
            AF=med(df, p, "AF", c, 10 if p != "RR-100" else 100),
            AS=med(df, p, "AS", c, 10 if p != "RR-100" else 100),
        )
        for c in ("A0", "A3_star")
        for p in ("FIFO", "SEPT", "SPT", "RR-10", "SERPT", "SRPT")
    }
    ad = {}
    for p, m in PM:
        R = An.ratio_table(df, p, m)
        a = R.groupby("condition").abs_diff.mean()
        ad[KEY(p, m)] = dict(A0=f(a["A0"]), A3_star=f(a["A3_star"]))
    o["abs_diff_mean"] = ad
    dist = {}
    for est, orc in (("SEPT", "SPT"), ("SERPT", "SRPT")):
        R = An.ratio_table(df, (est, orc), "AF")
        g = R.groupby("condition").R.median()
        dist[f"{est}/{orc}"] = dict(A0=f(g["A0"]), A3_star=f(g["A3_star"]))
    o["distance_median_AF"] = dist
    t1 = An.table1(df, "SEPT/FIFO")
    o["peak1s"] = {c: f(r.peak1s) for c, r in t1.iterrows()}
    o["c2hat_realised"] = {c: f(r.c2hat) for c, r in t1.iterrows()}
    out[name] = o

t = pd.read_csv(ROOT / "out/tier0/summary.csv")
t = t[t.chi == 0.9]
ts = {
    c: f(t[(t.condition == c) & (t.policy == "FIFO")].arr_c2hat_ratio_all.mean())
    for c in t.condition.unique()
}
out["tier0_c2hat_realised_FIFO_rows"] = ts
# c2 (K=60 slots/minute) at the CURRENT frozen alpha levels (DESIGN_FREEZE.json), not hard-coded values
out["c2_from_alpha_K60"] = {
    f"{fr[k]:.6g}": 59 / (60 * fr[k] + 1)
    for k in ("alpha_mild", "alpha_med", "alpha_star", "alpha_stress")
}
json.dump(out, open(ROOT / "out/report_values.json", "w"), indent=1)
print("ok")
