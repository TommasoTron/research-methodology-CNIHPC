"""Does the shift D-bar (A3* vs A0) collapse onto the baseline queueing level? Exploratory.

For each setting (same-mix load 0.70-0.90; nested chi 0.7/0.8/1.0; m = 10, 30, 40, 50) computes
D-bar (SE) for SEPT/FIFO and
SERPT/RR-10 (AF, AS) and two queueing variables: x1 = median (over instances x seeds) of FIFO's AF
under A0, and
x2 = median FIFO AF(A0) / median processing time of the instance's invocations (dimensionless).
Median processing times are recomputed by regenerating A0 with the run's generator (check: sumP
matches the summary).
Fit D = a + b log10 x on the load points only (same mix 0.70-0.90, without chi=1.0); residuals for
the m and nested points.
Regenerating A0 needs the preprocessed trace (out/data) unless out/scope_queueing/medp.csv is
present, as shipped.

Usage: PYTHONPATH=. python scripts/scope_queueing.py  -> out/scope_queueing/{scope_queueing.csv,
fit.json, fig_x1.*, fig_x2.*}
"""

import json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from faasburst import ROOT, analysis as An, arrivals as A, instance as I

OUT = ROOT / "out/scope_queueing"
OUT.mkdir(exist_ok=True)
PAIRS = ["SEPT/FIFO", "SERPT/RR-10"]
MET = ["AF", "AS"]
rd = lambda p: pd.read_csv(ROOT / p)
mf = rd("out/tier2_mixfixed/summary.csv")
ls = rd("out/tier2_loadsweep/summary.csv")
t0 = rd("out/tier0/summary.csv")
t2 = rd("out/tier2/summary.csv")
n08 = rd("out/tier2_nested08/summary.csv")
t3 = rd("out/tier3/summary.csv")
t0 = t0[(t0.tier == "T0") & t0.condition.isin(["A0", "A3_star"])]
# (key, label, group, df, scale_to, grid)
S = (
    [("load0.70", "0.70", "load", mf, 0.7, None)]
    + [
        (f"load{x:.2f}", f"{x:.2f}", "load", ls[np.isclose(ls.scale_to, x)], x, None)
        for x in (0.75, 0.80, 0.85)
    ]
    + [
        ("load0.90", "0.90 (m20)", "load", t0, None, None),
        ("nest0.7", "nest 0.7", "nested", t2[t2.chi == 0.7], None, None),
        ("nest0.8", "nest 0.8", "nested", n08, None, sorted(set(I.GRID) | {0.8})),
        ("nest1.0", "nest 1.0 (instab.)", "unstable", t2[t2.chi == 1.0], None, None),
        ("m10", "m10", "core", t3[t3.m == 10], None, None),
        ("m50", "m50", "core", t3[t3.m == 50], None, None),
    ]
)
p3b = ROOT / "out/tier3_m3040/summary.csv"
if p3b.exists():
    d = pd.read_csv(p3b)
    S += [(f"m{m}", f"m{m}", "core", d[d.m == m], None, None) for m in (30, 40)]


def medp(t):
    from faasburst.run import _chain

    ch = _chain(t["instance"], t["m"], t["grid"])
    d = I.instance_data(ch, t["chi"])
    if t["scale_to"] is not None:
        d = I.scale_load(d, t["scale_to"])
    g = A.generate(d, "A0", t["seed"])
    return dict(
        key=t["key"],
        instance=t["instance"],
        seed=t["seed"],
        medp=float(np.median(g["p"])),
        meanp=float(np.mean(g["p"])),
        sumP_chk=float(np.sum(g["p"])),
    )


cache = OUT / "medp.csv"
if cache.exists():
    MP = pd.read_csv(cache)
else:
    jobs = []
    for key, lab, grp, df, sc, grid in S:
        b = df[(df.policy == "FIFO") & (df.condition == "A0")]
        jobs += [
            dict(
                key=key,
                instance=int(r.instance),
                seed=int(r.seed),
                chi=float(r.chi),
                m=int(r.m),
                scale_to=sc,
                grid=grid,
            )
            for r in b.itertuples()
        ]
    jobs.sort(
        key=lambda j: (j["instance"], j["m"], j["chi"], str(j["grid"]), j["scale_to"] or 0)
    )  # chains shared in the worker cache
    with ProcessPoolExecutor(4) as ex:
        MP = pd.DataFrame(list(ex.map(medp, jobs, chunksize=8)))
    MP.to_csv(cache, index=False)

rows = []
for key, lab, grp, df, sc, grid in S:
    b = df[(df.policy == "FIFO") & (df.condition == "A0")].merge(
        MP[MP.key == key], on=["instance", "seed"]
    )
    assert np.allclose(
        b.sumP, b.sumP_chk, rtol=1e-9
    ), f"sumP mismatch for {key}: regenerated arrivals differ from the run"
    b = b.assign(x2i=b.AF / b.medp)
    r = dict(
        key=key,
        label=lab,
        group=grp,
        chi_real=b.chi_real.mean(),
        n_exhausted=int(b.exhausted.sum()),
        x1_FIFO_AF_median=b.AF.median(),
        x2_AF_over_medp=b.x2i.median(),
        medp_median=b.medp.median(),
    )
    for p in PAIRS:
        for m in MET:
            D = An.D_i(df, p, m, "A3_star")
            r[f"{p}|{m}|Dbar"] = D.mean()
            r[f"{p}|{m}|se"] = D.std(ddof=1) / np.sqrt(len(D))
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(OUT / "scope_queueing.csv", index=False)

fit = {}
style = {
    "load": ("tab:blue", "o"),
    "core": ("tab:red", "s"),
    "nested": ("tab:green", "^"),
    "unstable": ("0.5", "x"),
}
for xk, xl in (
    ("x1_FIFO_AF_median", "FIFO median AF under A0 (ms)"),
    ("x2_AF_over_medp", "FIFO median AF / median processing time (A0)"),
):
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    fit[xk] = {}
    for ax, (p, m) in zip(axs.ravel(), [(p, m) for p in PAIRS for m in MET]):
        c = f"{p}|{m}"
        L = R[R.group == "load"]
        lx = np.log10(L[xk])
        y = L[f"{c}|Dbar"]
        b1, b0 = np.polyfit(lx, y, 1)
        rm = float(np.sqrt(np.mean((y - (b0 + b1 * lx)) ** 2)))
        res = {}
        for r in R.itertuples():
            pr = b0 + b1 * np.log10(getattr(r, xk))
            ob = R.loc[r.Index, f"{c}|Dbar"]
            se = R.loc[r.Index, f"{c}|se"]
            res[r.key] = dict(
                group=r.group,
                obs=float(ob),
                pred=float(pr),
                resid=float(ob - pr),
                resid_over_se=float((ob - pr) / se),
            )
        fit[xk][c] = dict(
            intercept=float(b0),
            slope_per_decade=float(b1),
            rmse_load=rm,
            monotone_load=bool(
                np.all(np.diff(y.values[np.argsort(L[xk].values)]) > 0)
                or np.all(np.diff(y.values[np.argsort(L[xk].values)]) < 0)
            ),
            residuals=res,
            core_rmse=float(
                np.sqrt(np.mean([v["resid"] ** 2 for k, v in res.items() if v["group"] == "core"]))
            ),
            core_max_abs_resid_over_se=float(
                max(abs(v["resid_over_se"]) for v in res.values() if v["group"] == "core")
            ),
        )
        xs = np.logspace(np.log10(R[xk].min()) - 0.1, np.log10(R[xk].max()) + 0.1, 50)
        ax.plot(xs, b0 + b1 * np.log10(xs), "-", color="tab:blue", alpha=0.3, lw=1)
        for g, (col, mk) in style.items():
            q = R[R.group == g]
            if len(q) == 0:
                continue
            ax.errorbar(
                q[xk],
                q[f"{c}|Dbar"],
                yerr=1.96 * q[f"{c}|se"],
                fmt=mk,
                color=col,
                capsize=2,
                ms=6,
                label={
                    "load": "same-mix load 0.70-0.90 (fit)",
                    "core": "core m",
                    "nested": "nested chi",
                    "unstable": "chi=1.0 unstable (excluded)",
                }[g],
            )
        for r in R.itertuples():
            ax.annotate(
                r.label,
                (getattr(r, xk), R.loc[r.Index, f"{c}|Dbar"]),
                fontsize=7,
                xytext=(3, 4),
                textcoords="offset points",
            )
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log")
        ax.set_title(
            f"{p} {m}  (load-fit RMSE {rm:.2f}, core RMSE {fit[xk][c]['core_rmse']:.2f})",
            fontsize=10,
        )
        ax.set_xlabel(xl)
        ax.set_ylabel("D-bar = log R(A3*) - log R(A0)")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(
        "Does the shift collapse onto baseline queueing? (exploratory, post hoc; error bars +-1.96 "
        "SE; line = log-x fit on load points)",
        fontsize=10,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_{xk.split('_')[0]}.{ext}", dpi=130)
    plt.close(fig)
json.dump(fit, open(OUT / "fit.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(R.round(4).to_string())
for xk in fit:
    print(xk)
    for c, v in fit[xk].items():
        print(
            " ",
            c,
            "slope",
            round(v["slope_per_decade"], 3),
            "rmse_load",
            round(v["rmse_load"], 3),
            "core_rmse",
            round(v["core_rmse"], 3),
            "core max |res|/se",
            round(v["core_max_abs_resid_over_se"], 1),
            {
                k: round(r["resid_over_se"], 1)
                for k, r in v["residuals"].items()
                if r["group"] in ("core", "nested")
            },
        )
