"""Effect of the number of cores under uniform arrivals (A0), compared with Przybylski et al. 2021
(Fig. 6). Exploratory.
R = metric(data-driven) / metric(baseline): mean over seeds per instance, geometric mean over
instances; then each policy relative to RR-10 (median over instances).
Sources: out/tier3 (m=10, 50), out/tier0 (m=20), condition A0.
Usage: PYTHONPATH=. python scripts/scope_paper_core.py  -> out/scope_queueing/paper_core.{json,md}
"""

import json
import numpy as np, pandas as pd
from faasburst import ROOT, analysis as An

OUT = ROOT / "out/scope_queueing"
OUT.mkdir(exist_ok=True)
t0 = pd.read_csv(ROOT / "out/tier0/summary.csv")
t0 = t0[(t0.tier == "T0") & (t0.condition == "A0")]
t3 = pd.read_csv(ROOT / "out/tier3/summary.csv")
t3 = t3[t3.condition == "A0"]
sets = {10: t3[t3.m == 10], 20: t0, 50: t3[t3.m == 50]}
An.PAIRS.update({"SPT/FIFO": ("SPT", "FIFO"), "SRPT/RR-10": ("SRPT", "RR-10")})
PAIRS = list(An.PAIRS)
res = {"R_geomean": {}, "R_geomean_logmean_seeds": {}, "rel_RR10_median": {}}
for m, d in sets.items():
    for p in PAIRS:
        for met in ("AF", "AS"):
            R = An.ratio_table(d, p, met)
            res["R_geomean"][f"{p}|{met}|m={m}"] = float(
                np.exp(np.log(R.groupby("instance").R.mean()).mean())
            )
            res["R_geomean_logmean_seeds"][f"{p}|{met}|m={m}"] = float(
                np.exp(np.log(R.R).groupby(R.instance).mean().mean())
            )
    pv = d.groupby(["instance", "policy"])[["AF", "AS"]].mean()
    for pol in ("FIFO", "SEPT", "SPT", "SERPT", "SRPT"):
        for met in ("AF", "AS"):
            r = pv.xs(pol, level="policy")[met] / pv.xs("RR-10", level="policy")[met]
            res["rel_RR10_median"][f"{pol}|{met}|m={m}"] = dict(
                median=float(r.median()),
                q25=float(r.quantile(0.25)),
                q75=float(r.quantile(0.75)),
                n=int(len(r)),
            )
# Box medians read off Fig. 6 of Przybylski et al. 2021 (approximate: the paper gives no numbers)
res["paper_fig6_median_approx"] = {
    "SEPT-RE AF/FIFO": {10: 0.09, 20: 0.12, 50: 0.11, 100: 0.30},
    "SERPT-RE-LIM AF/RR-10": {10: 0.75, 20: 0.73, 50: 0.85, 100: 0.95},
    "SEPT-RE AS/FIFO": {10: 0.013, 20: 0.010, 50: 0.006, 100: 0.009},
    "SERPT-RE-LIM AS/RR-10": {10: 0.35, 20: 0.40, 50: 0.50, 100: 0.85},
    "SPT AS/FIFO": {10: 0.003, 20: 0.002, 50: 0.0015, 100: 0.003},
    "SRPT AS/RR-10": {10: 0.22, 20: 0.30, 50: 0.50, 100: 0.85},
}
json.dump(res, open(OUT / "paper_core.json", "w"), indent=1)
for k, v in res["R_geomean"].items():
    print(k, round(v, 4), round(res["R_geomean_logmean_seeds"][k], 4))
for k, v in res["rel_RR10_median"].items():
    print(k, {a: round(b, 4) for a, b in v.items()})
L = [
    "# Number of cores, A0 (uniform arrivals) vs Przybylski et al. 2021 Fig. 6 (exploratory)",
    "",
    "R = data-driven/baseline, geometric mean over the 20 instances (seed mean per instance), A0, "
    "chi=0.9. Paper: box medians (approximate, read off the figure; 20 instances, Poisson "
    "arrivals).",
    "",
    "| pair, metric | m=10 | m=20 | m=50 | paper m=10/20/50/100 (approx.) |",
    "|---|---|---|---|---|",
]
pf = res["paper_fig6_median_approx"]
mp = {
    "SEPT/FIFO|AF": "SEPT-RE AF/FIFO",
    "SEPT/FIFO|AS": "SEPT-RE AS/FIFO",
    "SERPT/RR-10|AF": "SERPT-RE-LIM AF/RR-10",
    "SERPT/RR-10|AS": "SERPT-RE-LIM AS/RR-10",
    "SPT/FIFO|AS": "SPT AS/FIFO",
    "SRPT/RR-10|AS": "SRPT AS/RR-10",
}
for p in PAIRS:
    for met in ("AF", "AS"):
        k = f"{p}|{met}"
        v = [res["R_geomean"][f"{k}|m={m}"] for m in (10, 20, 50)]
        q = pf.get(mp.get(k, ""), {})
        L.append(
            f"| {p} {met} | {v[0]:.4g} | {v[1]:.4g} | {v[2]:.4g} | "
            f"{'/'.join(str(q[x]) for x in (10, 20, 50, 100)) if q else 'n/a'} |"
        )
L += [
    "",
    "Median over instances of (policy metric)/(RR-10 metric):",
    "",
    "| policy, metric | m=10 | m=20 | m=50 |",
    "|---|---|---|---|",
]
for pol in ("FIFO", "SEPT", "SPT", "SERPT", "SRPT"):
    for met in ("AF", "AS"):
        L.append(
            f"| {pol} {met} | "
            + " | ".join(
                f"{res['rel_RR10_median'][f'{pol}|{met}|m={m}']['median']:.4g}"
                for m in (10, 20, 50)
            )
            + " |"
        )
open(OUT / "paper_core.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
