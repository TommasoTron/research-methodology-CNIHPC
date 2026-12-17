"""Evaluation of the 100-instance confirmation run. Instances 5001-5100, seeds 31-32; pilot
4001-4020, seed 30.
Same definitions as the 20-instance evaluations: D_i = mean over seeds of log R_i(A3*) - log
R_i(A0); D-bar = mean over instances;
95% percentile bootstrap CI (10000 resamples of instances, fixed seed); counts of negative/positive D_i.
Verdicts are given against the OLD delta (DESIGN_FREEZE.json), the NEW delta (pilot 4001-4020, same
formula as pilot_delta.py:
2 sd(D_i, ddof=1) / sqrt(n_main) with n_main=20 as in the freeze; n_main=100 is reported as a
sensitivity) and the margin +-0.095.
Compared with the original 20-instance values (out/tier0, out/tier2_loadsweep, out/tier3). Also fits
the queueing
dependence of D-bar (out/confirm100/queueing*.{csv,json}).
Usage: PYTHONPATH=. python scripts/confirm100_eval.py  -> out/confirm100/{summary.json, summary.md,
queueing.csv, queueing_fit.json}
"""

import json
import numpy as np, pandas as pd
from faasburst import ROOT, analysis as An

FR = json.load(open(ROOT / "DESIGN_FREEZE.json"))
OUT = ROOT / "out/confirm100"
MARGIN = 0.095
NB = 10000
PAIRS = ["SEPT/FIFO", "SERPT/RR-10"]
MET = ["AF", "AS"]
KEYS = [f"{p}|{m}" for p in PAIRS for m in MET]
LEV = ["A3_mild", "A3_med", "A3_star", "A3_stress"]
rd = lambda p: pd.read_csv(ROOT / p)


def boot(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def verdict(mean, ci, dl):
    if mean > dl:
        v = "D>+delta (vantaggio cala)"
    elif mean < -dl:
        v = "D<-delta (vantaggio cresce)"
    else:
        v = "|D|<=delta (invariato)"
    return v + ("; IC95 oltre delta" if (ci[0] > dl or ci[1] < -dl) else "")


def cell(df, level, deltas):
    out = {}
    for p in PAIRS:
        for m in MET:
            D = An.D_i(df, p, m, level)
            mean = float(D.mean())
            ci = boot(D.values)
            k = f"{p}|{m}"
            out[k] = dict(
                Dbar=mean,
                ci95=ci,
                n=int(len(D)),
                n_pos=int((D > 0).sum()),
                n_neg=int((D < 0).sum()),
                margin_ok=bool(ci[0] > -MARGIN and ci[1] < MARGIN),
                verdict_old=verdict(mean, ci, deltas["old"][k]),
                verdict_new=verdict(mean, ci, deltas["new"][k]),
                geomean_R_A0=float(
                    np.exp(np.log(An.ratio_table(df[df.condition == "A0"], p, m).R).mean())
                ),
                geomean_R_A3star=(
                    float(
                        np.exp(np.log(An.ratio_table(df[df.condition == "A3_star"], p, m).R).mean())
                    )
                    if level == "A3_star"
                    else None
                ),
            )
    return out


# delta: old (frozen) vs new (pilot 4001-4020, same formula as pilot_delta.py)
pil = rd("out/confirm100/pilot/summary.csv")
old = {k: FR["delta_per_combo"][k]["delta"] for k in KEYS}
new = {}
new100 = {}
dp = {}
for p in PAIRS:
    for m in MET:
        D = An.D_i(pil, p, m, "A3_star")
        k = f"{p}|{m}"
        new[k] = float(An.delta_from_pilot(D, 20))
        new100[k] = float(An.delta_from_pilot(D, 100))
        dp[k] = dict(Dbar_pilot=float(D.mean()), sd=float(np.std(D, ddof=1)), n=int(len(D)))
deltas = dict(old=old, new=new)
res = dict(
    note=(
        "Conferma a 100 istanze, istanze/seed nuovi, stesso disegno. delta nuovo = formula "
        "pilot_delta.py con n_main=20 (come freeze delta_n_main); delta_new_n100 = stessa formula "
        "con n_main=100 (solo sensibilita')."
    ),
    ids=dict(pilot="4001-4020 seed 30", confirm="5001-5100 seed 31,32"),
    delta=dict(old=old, new=new, new_n100=new100, pilot=dp),
)
# main setting
cm = rd("out/confirm100/main/summary.csv")
t0 = rd("out/tier0/summary.csv")
t0 = t0[(t0.tier == "T0") & t0.condition.isin(["A0"] + LEV)]
main = {}
for nm, df in (("n100", cm), ("n20", t0)):
    main[nm] = {lv: cell(df, lv, deltas) for lv in LEV}
    seq = {
        (p, m): [main[nm][lv][f"{p}|{m}"]["Dbar"] for lv in ("A3_mild", "A3_med", "A3_star")]
        for p in PAIRS
        for m in MET
    }
    Db = {(p, m): main[nm]["A3_star"][f"{p}|{m}"]["Dbar"] for p in PAIRS for m in MET}
    main[nm]["decide"] = {}
    for tag in ("old", "new"):
        e, det = An.decide(
            Db, {(p, m): deltas[tag][f"{p}|{m}"] for p in PAIRS for m in MET}, dose=seq
        )
        main[nm]["decide"][tag] = dict(esito=e)
res["main"] = main
# load sweep and m=50
ls100 = rd("out/confirm100/ls/summary.csv")
ls20 = rd("out/tier2_loadsweep/summary.csv")
m50 = rd("out/confirm100/m50/summary.csv")
t3 = rd("out/tier3/summary.csv")
res["ls"] = {
    f"{x:.2f}": dict(
        n100=cell(ls100[np.isclose(ls100.scale_to, x)], "A3_star", deltas),
        n20=cell(ls20[np.isclose(ls20.scale_to, x)], "A3_star", deltas),
    )
    for x in (0.80, 0.85)
}
res["m50"] = dict(
    n100=cell(m50[m50.m == 50], "A3_star", deltas), n20=cell(t3[t3.m == 50], "A3_star", deltas)
)
res["load"] = {
    nm: float(df[(df.policy == "FIFO") & (df.condition == "A0")].chi_real.mean())
    for nm, df in (
        ("main", cm),
        ("ls0.80", ls100[np.isclose(ls100.scale_to, 0.8)]),
        ("ls0.85", ls100[np.isclose(ls100.scale_to, 0.85)]),
        ("m50", m50),
    )
}
res["n_exhausted"] = {
    nm: int(df[(df.policy == "FIFO") & (df.condition == "A0")].exhausted.sum())
    for nm, df in (("main", cm), ("ls", ls100), ("m50", m50))
}
# remaining RQ3 cells
X = {}


def ld(n):
    return rd(f"out/confirm100/{n}/summary.csv")


t2 = rd("out/tier2/summary.csv")
n08 = rd("out/tier2_nested08/summary.csv")
mf = rd("out/tier2_mixfixed/summary.csv")
t3b = rd("out/tier3_m3040/summary.csv")
SRC = {
    "nested07": (ld("nested07"), t2[t2.chi == 0.7], "chi_target", 0.7),
    "nested08": (ld("nested08"), n08, "chi_target", 0.8),
    "chi10": (ld("chi10"), t2[t2.chi == 1.0], "chi_target", 1.0),
    "mf07": (ld("mf07"), mf, "chi_target", 0.7),
    "ls075": (ld("ls075"), ls20[np.isclose(ls20.scale_to, 0.75)], "chi_target", 0.75),
    "ls0825": (ld("ls0825"), None, "chi_target", 0.825),
    "m10": (ld("m10"), t3[t3.m == 10], "m", 10),
}
d3 = ld("m3040")
for m in (30, 40):
    SRC[f"m{m}"] = (d3[d3.m == m], t3b[t3b.m == m], "m", m)
for nm, (d1, d0, col, tgt) in SRC.items():
    assert (d1[col] == tgt).all() if col == "m" else np.allclose(d1[col], tgt), nm
    X[nm] = dict(
        n100=cell(d1, "A3_star", deltas),
        n20=cell(d0, "A3_star", deltas) if d0 is not None else None,
    )
res["ext"] = X
res["ext_load"] = {
    nm: dict(
        chi_real=float(d1[(d1.policy == "FIFO") & (d1.condition == "A0")].chi_real.mean()),
        n_exhausted=int(d1[(d1.policy == "FIFO") & (d1.condition == "A0")].exhausted.sum()),
    )
    for nm, (d1, _, _, _) in SRC.items()
}
# Right panel of the dose-response figure (same method as scope_queueing.py: x1 = median over
# instances x seeds of FIFO's AF under A0;
# fit D = a + b log10 x on the fixed-mix load points only)
PQ = "SEPT/FIFO"
MQ = "AF"
sq_old = pd.read_csv(ROOT / "out/scope_queueing/scope_queueing.csv").set_index("key")
fit_old = json.load(open(ROOT / "out/scope_queueing/fit.json"))["x1_FIFO_AF_median"]


def point(key, label, group, df):
    b = df[(df.policy == "FIFO") & (df.condition == "A0")]
    r = dict(
        key=key,
        label=label,
        group=group,
        chi_real=float(b.chi_real.mean()),
        n_exhausted=int(b.exhausted.sum()),
        x1_FIFO_AF_median=float(b.AF.median()),
    )
    for p in PAIRS:
        for m in MET:
            D = An.D_i(df, p, m, "A3_star")
            r[f"{p}|{m}|Dbar"] = float(D.mean())
            r[f"{p}|{m}|se"] = float(D.std(ddof=1) / np.sqrt(len(D)))
    return r


cm_ = cm[cm.condition.isin(["A0", "A3_star"])]
ls_ = lambda x: ls100[np.isclose(ls100.scale_to, x)]
S = [
    point("load0.70", "0.70", "load", SRC["mf07"][0]),
    point("load0.75", "0.75", "load", SRC["ls075"][0]),
    point("load0.80", "0.80", "load", ls_(0.80)),
    point("load0.825", "0.825", "load825", SRC["ls0825"][0]),
    point("load0.85", "0.85", "load", ls_(0.85)),
    point("load0.90", "0.90 (m20)", "load", cm_),
    point("nest0.7", "nest 0.7", "nested", SRC["nested07"][0]),
    point("nest0.8", "nest 0.8", "nested", SRC["nested08"][0]),
    point("nest1.0", "nest 1.0 (instab.)", "unstable", SRC["chi10"][0]),
    point("m10", "m10", "core", SRC["m10"][0]),
    point("m30", "m30", "core", SRC["m30"][0]),
    point("m40", "m40", "core", SRC["m40"][0]),
    point("m50", "m50", "core", m50[m50.m == 50]),
]
QR = pd.DataFrame(S)
QR.to_csv(OUT / "queueing.csv", index=False)


def dofit(sel, c):
    L_ = QR[QR.group.isin(sel)]
    lx = np.log10(L_.x1_FIFO_AF_median)
    y = L_[f"{c}|Dbar"]
    b1, b0 = np.polyfit(lx, y, 1)
    rm = float(np.sqrt(np.mean((y - (b0 + b1 * lx)) ** 2)))
    return dict(
        intercept=float(b0),
        slope_per_decade=float(b1),
        rmse_load=rm,
        x_cross=float(10 ** (-b0 / b1)),
        n_points=int(len(L_)),
    )


def resid(fit, row, c):
    pr = fit["intercept"] + fit["slope_per_decade"] * np.log10(row["x1_FIFO_AF_median"])
    return float(row[f"{c}|Dbar"] - pr), float((row[f"{c}|Dbar"] - pr) / row[f"{c}|se"])


def lcross(df_, c, xs_col):
    L_ = df_.sort_values(xs_col)
    xs = L_[xs_col].values
    ys = L_[f"{c}|Dbar"].values
    return [
        float(xs[i] - ys[i] * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i]))
        for i in range(len(xs) - 1)
        if ys[i] * ys[i + 1] < 0
    ]


QF = {}
for p in PAIRS:
    for m in MET:
        c = f"{p}|{m}"
        fo = fit_old[c]
        fo = dict(
            intercept=fo["intercept"],
            slope_per_decade=fo["slope_per_decade"],
            rmse_load=fo["rmse_load"],
            x_cross=float(10 ** (-fo["intercept"] / fo["slope_per_decade"])),
        )
        fn = dofit(["load"], c)
        fn2 = dofit(["load", "load825"], c)
        pts = []
        for r in QR.to_dict("records"):
            _, rs = resid(fn, r, c)
            o = sq_old.loc[r["key"]] if r["key"] in sq_old.index else None
            pts.append(
                dict(
                    key=r["key"],
                    group=r["group"],
                    x=r["x1_FIFO_AF_median"],
                    D=r[f"{c}|Dbar"],
                    se=r[f"{c}|se"],
                    rs=rs,
                    x_old=float(o.x1_FIFO_AF_median) if o is not None else None,
                    D_old=float(o[f"{c}|Dbar"]) if o is not None else None,
                    rs_old=(
                        fit_old[c]["residuals"][r["key"]]["resid_over_se"]
                        if r["key"] in fit_old[c]["residuals"]
                        else None
                    ),
                )
            )
        core = [q for q in pts if q["group"] == "core"]
        LD = QR[QR.group.isin(["load", "load825"])].assign(
            ld=lambda d: d.key.str.replace("load", "").astype(float)
        )
        LD0 = LD[LD.key != "load0.825"]
        Lo = sq_old[sq_old.group == "load"].assign(
            ld=lambda d: [float(k.replace("load", "")) for k in d.index]
        )
        QF[c] = dict(
            fit=fn,
            fit_with0825=fn2,
            old=fo,
            points=pts,
            core_rmse=float(
                np.sqrt(
                    np.mean(
                        [
                            (q["D"] - (fn["intercept"] + fn["slope_per_decade"] * np.log10(q["x"])))
                            ** 2
                            for q in core
                        ]
                    )
                )
            ),
            core_max_rs=float(max(abs(q["rs"]) for q in core)),
            m50_rs=[q["rs"] for q in pts if q["key"] == "m50"][0],
            m50_rs_old=fit_old[c]["residuals"]["m50"]["resid_over_se"],
            load_cross_100=lcross(LD0, c, "ld"),
            load_cross_100_with0825=lcross(LD, c, "ld"),
            load_cross_20=lcross(Lo, c, "ld"),
        )
json.dump(
    dict(
        note=(
            "ESPLORATIVO. Stesso metodo di scripts/scope_queueing.py (x1 = mediana di AF di FIFO "
            "sotto A0 su istanze x seed; fit D = a + b log10 x sui punti di carico a mix fisso "
            "0,70-0,90), 100 istanze (5001-5100, seed 31-32). 'old' = out/scope_queueing/fit.json "
            "(20 istanze). x_cross = x in cui il fit vale 0. fit_with0825 aggiunge il carico 0,825."
        ),
        combos=QF,
    ),
    open(OUT / "queueing_fit.json", "w"),
    indent=1,
)
Q = QF["SEPT/FIFO|AF"]
Q["load_cross_100"] = ", ".join(f"{v:.3f}" for v in Q["load_cross_100"]) or "none"
Q["load_cross_20"] = ", ".join(f"{v:.3f}" for v in Q["load_cross_20"]) or "none"
json.dump(res, open(OUT / "summary.json", "w"), indent=1)
# markdown summary
f = (
    lambda c: f"{c['Dbar']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] {c['n_neg']}-/{c['n_pos']}+"
)
L = [
    "# 100-instance confirmation",
    "",
    "Instances 5001-5100, seeds 31-32 (pilot 4001-4020, seed 30). D-bar = mean over instances of "
    "log R(A3) - log R(A0); 95% bootstrap CI (10000 resamples of instances); "
    "`n-/n+` = instances with D_i<0 / >0. Compared with the original 20-instance runs (same "
    "bootstrap CI). The ls/m50 cells are exploratory, the main setting is the confirmation.",
    "",
    "## delta: old (frozen, 5-instance pilot) vs new (20-instance pilot, n_main=20) vs new with n_main=100",
    "",
    "| combination | old delta | new delta | new delta (n_main=100) | pilot D-bar (20) | sd D_i |",
    "|---|---|---|---|---|---|",
]
for k in KEYS:
    L.append(
        f"| {k.replace('|', ' ')} | {old[k]:.3f} | {new[k]:.3f} | {new100[k]:.3f} | "
        f"{dp[k]['Dbar_pilot']:+.3f} | {dp[k]['sd']:.3f} |"
    )
L += [
    "",
    f"Mean realised load (A0): "
    + ", ".join(f"{k} {v:.4f}" for k, v in res["load"].items())
    + f"; exhausted instances: {res['n_exhausted']}.",
    "",
    "## Main setting (chi=0.9, m=20, nested)",
    "",
    "| combination | level | 20 instances: D-bar [CI95] neg/pos | 100 instances: D-bar [CI95] "
    "neg/pos | verdict 100 (old delta) | verdict 100 (new delta) | CI within +-0.095 |",
    "|---|---|---|---|---|---|---|",
]
for k in KEYS:
    for lv in LEV:
        a, b = main["n20"][lv][k], main["n100"][lv][k]
        L.append(
            f"| {k.replace('|', ' ')} | {lv} | {f(a)} | {f(b)} | {b['verdict_old']} | "
            f"{b['verdict_new']} | {'yes' if b['margin_ok'] else 'no'} |"
        )
L += [
    "",
    "Decision rule (decide, with mild/med/alpha* dose-response): "
    + "; ".join(
        f"{nm}: old delta -> {main[nm]['decide']['old']['esito']}, new delta -> "
        f"{main[nm]['decide']['new']['esito']}"
        for nm in ("n20", "n100")
    ),
    "",
    "Geometric mean of R (A0 vs A3 alpha*), 100 instances x 2 seeds [20 instances in brackets]:",
    "",
    "| combination | R A0 | R A3* |",
    "|---|---|---|",
]
for k in KEYS:
    a, b = main["n100"]["A3_star"][k], main["n20"]["A3_star"][k]
    L.append(
        f"| {k.replace('|', ' ')} | {a['geomean_R_A0']:.4f} [{b['geomean_R_A0']:.4f}] | "
        f"{a['geomean_R_A3star']:.4f} [{b['geomean_R_A3star']:.4f}] |"
    )
L += [
    "",
    "## Exploratory cells: chi=0.80 / 0.85 (fixed mix, m=20) and m=50 (A0 vs A3 alpha*)",
    "",
    "| cell | combination | 20 instances | 100 instances | verdict 100 (old delta) | verdict 100 "
    "(new delta) | CI within +-0.095 | R A0 -> A3* (100) |",
    "|---|---|---|---|---|---|---|---|",
]
for cn, cc in [(f"chi={x}", v) for x, v in res["ls"].items()] + [("m=50", res["m50"])]:
    for k in KEYS:
        a, b = cc["n20"][k], cc["n100"][k]
        L.append(
            f"| {cn} | {k.replace('|', ' ')} | {f(a)} | {f(b)} | {b['verdict_old']} | "
            f"{b['verdict_new']} | {'yes' if b['margin_ok'] else 'no'} | {b['geomean_R_A0']:.3f} "
            f"-> {b['geomean_R_A3star']:.3f} |"
        )
EXT_L = [
    "",
    "## Remaining RQ3 cells (exploratory; instances 5001-5100, seeds 31-32), A0 vs A3 alpha*",
    "",
    "| cell | combination | 20 instances | 100 instances | verdict 100 (old delta) | verdict 100 "
    "(new delta) | CI within +-0.095 | R A0 -> A3* (100) |",
    "|---|---|---|---|---|---|---|---|",
]
for cn, cc in res["ext"].items():
    for k in KEYS:
        b = cc["n100"][k]
        a = cc["n20"][k] if cc["n20"] else None
        EXT_L.append(
            f"| {cn} | {k.replace('|', ' ')} | {f(a) if a else 'n/a (new cell)'} | {f(b)} | "
            f"{b['verdict_old']} | {b['verdict_new']} | {'yes' if b['margin_ok'] else 'no'} | "
            f"{b['geomean_R_A0']:.3f} -> {b['geomean_R_A3star']:.3f} |"
        )
L += EXT_L
L += [
    "",
    "## Right panel of the dose-response figure: D-bar SEPT/FIFO AF against the median AF of FIFO "
    "(A0), 100 instances (method of scripts/scope_queueing.py)",
    "",
    "Fit D = a + b log10(x) on the fixed-mix load points (0.70, 0.75, 0.80, 0.85, 0.90; same "
    f"points as the original): 100 instances a={Q['fit']['intercept']:.3f}, "
    f"b={Q['fit']['slope_per_decade']:.3f}, RMSE {Q['fit']['rmse_load']:.3f}, zero crossing at "
    f"x={Q['fit']['x_cross']:.0f} ms; "
    f"20 instances a={Q['old']['intercept']:.3f}, b={Q['old']['slope_per_decade']:.3f}, RMSE "
    f"{Q['old']['rmse_load']:.3f}, crossing x={Q['old']['x_cross']:.0f} ms. Fit with 0.825 added: "
    f"a={Q['fit_with0825']['intercept']:.3f}, b={Q['fit_with0825']['slope_per_decade']:.3f}, "
    f"crossing x={Q['fit_with0825']['x_cross']:.0f} ms. "
    "Crossing in load (linear interpolation of D-bar between adjacent loads): 100 instances "
    f"{Q['load_cross_100']}, 20 instances {Q['load_cross_20']}.",
    "",
    "| point | group | x (FIFO median AF) 20 -> 100 | D-bar 20 -> 100 | residual/SE from the fit "
    "(20 -> 100) |",
    "|---|---|---|---|---|",
]
for r in Q["points"]:
    L.append(
        f"| {r['key']} | {r['group']} | "
        f"{r['x_old'] if r['x_old'] is None else format(r['x_old'], '.0f')} -> {r['x']:.0f} | "
        f"{r['D_old'] if r['D_old'] is None else format(r['D_old'], '+.3f')} -> {r['D']:+.3f} | "
        f"{r['rs_old'] if r['rs_old'] is None else format(r['rs_old'], '+.1f')} -> {r['rs']:+.1f} |"
    )
L += [
    "",
    f"Point at 50 cores: residual/SE {Q['m50_rs']:+.1f} with 100 instances ({Q['m50_rs_old']:+.1f} "
    f"with 20); m=10..50: RMSE from the fit {Q['core_rmse']:.3f}, max |res|/SE "
    f"{Q['core_max_rs']:.1f}.",
]
open(OUT / "summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
