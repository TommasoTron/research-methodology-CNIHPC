"""Numbers quoted in the report that come from the 100-instance confirmation run (out/confirm100,
instances 5001-5100, seeds 31-32).

Same methods as report_extra.py, report_values.py and confirm100_eval.py: R per instance = mean over
the 2 seeds;
D_i = log R_i(A3*) - log R_i(A0); Dbar = mean over instances; 95% percentile bootstrap (10000
resamples of instances, seed 0);
medians where the report uses medians. The replication (out/tier0_rep, 20 instances) is read unchanged.
Primary delta = pilot-based value recomputed for n=100 (summary.json: delta.new_n100), rescaled to the
n of the run judged (delta = 2 sd/sqrt(n), so x sqrt(100/n); replication n=20); the original delta from
DESIGN_FREEZE.json is reported as a sensitivity check.

Writes out/confirm100/report_values_c100.json.
Run: nice -n 19 env PYTHONPATH=. python scripts/report_values_c100.py [--skip-rerun]
Without --skip-rerun it reruns the C++ engine for the equity_by_size block.
"""

import argparse, json, os, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from faasburst import ROOT, analysis as An

C = ROOT / "out/confirm100"
NBOOT = 10000
MARGIN = float(np.log(1.1))
FR = json.load(open(ROOT / "DESIGN_FREEZE.json"))
S100 = json.load(open(C / "summary.json"))
PM = [("SEPT/FIFO", "AF"), ("SEPT/FIFO", "AS"), ("SERPT/RR-10", "AF"), ("SERPT/RR-10", "AS")]
K = lambda p, m: f"{p}|{m}"
DNEW = S100["delta"]["new_n100"]
DOLD = {k: FR["delta_per_combo"][k]["delta"] for k in DNEW}
LEVELS = ["A3_mild", "A3_med", "A3_star", "A3_stress"]
ORACLE = {"SEPT/FIFO": "SPT", "SERPT/RR-10": "SRPT"}
rd = lambda p: pd.read_csv(ROOT / p)


def boot_ci(x, stat=np.mean, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = stat(x[rng.integers(0, len(x), (NBOOT, len(x)))], axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def pm(df, pol, metric, cond):
    return df[(df.policy == pol) & (df.condition == cond)].groupby("instance")[metric].mean()


def geomR(df, pair, metric, cond):
    R = An.ratio_table(df, pair, metric)
    g = R.assign(lR=np.log(R.R)).groupby(["instance", "condition"]).lR.mean().unstack()
    return float(np.exp(g[cond].mean()))


def dstat(df, pair, metric, cond="A3_star", base="A0"):
    d = df[df.condition.isin([cond, base])]
    D = An.D_i(d, pair, metric, cond, base)
    n = len(D)
    return dict(
        Dbar=float(D.mean()),
        se=float(D.std(ddof=1) / np.sqrt(n)),
        ci95=boot_ci(D.values),
        n=int(n),
        n_pos=int((D > 0).sum()),
        n_neg=int((D < 0).sum()),
    )


def gap(df, pair, metric="AF"):
    dd, base = An.PAIRS[pair]
    g = {c: pm(df, base, metric, c) - pm(df, dd, metric, c) for c in ("A0", "A3_star")}
    dg = (g["A3_star"] - g["A0"]).dropna()
    return dict(
        median_A0=float(g["A0"].median()),
        median_A3=float(g["A3_star"].median()),
        n_gap_grows=int((dg > 0).sum()),
        n=int(len(dg)),
    )


def decide(Dbar, dl, dose):
    pair_key = lambda d: {tuple(k.split("|")): v for k, v in d.items()}
    return An.decide(pair_key(Dbar), pair_key(dl), dose=pair_key(dose))[0]


def main_block(df, deltas_label):
    o = dict(combos={}, dose={}, levels={})
    n_run = int(df.instance.nunique())
    dprim = {k: v * np.sqrt(100 / n_run) for k, v in DNEW.items()}  # 2 sd/sqrt(n) with n = instances of this run
    for p, m in PM:
        k = K(p, m)
        s = dstat(df, p, m)
        s["R_A0"] = geomR(df, p, m, "A0")
        s["R_A3star"] = geomR(df, p, m, "A3_star")
        s["R_pct_change"] = 100 * (s["R_A3star"] / s["R_A0"] - 1)
        s["med"] = dstat(df, p, m, "A3_med")
        s["delta_primary"] = dprim[k]
        s["delta_original"] = DOLD[k]
        s["delta_2SE_this_run"] = 2 * s["se"]
        s["margin_ok"] = bool(s["ci95"][0] > -MARGIN and s["ci95"][1] < MARGIN)
        s["gap"] = gap(df, p, m) if m == "AF" else None
        o["combos"][k] = s
        o["dose"][k] = {c: dstat(df, p, m, c) for c in LEVELS}
    Db = {k: v["Dbar"] for k, v in o["combos"].items()}
    ds = {k: [o["dose"][k][c]["Dbar"] for c in ("A3_mild", "A3_med", "A3_star")] for k in Db}
    o["verdict"] = dict(
        primary_delta=decide(Db, dprim, ds),
        original_delta=decide(Db, DOLD, ds),
        margin_0095=decide(Db, {k: MARGIN for k in Db}, ds),
        single_delta_max_original=decide(Db, {k: FR["delta"] for k in Db}, ds),
        delta_2SE_this_run=decide(Db, {k: 2 * o["combos"][k]["se"] for k in Db}, ds),
    )
    return o


def per_cell(df, cell_key=None):
    o = {}
    for p, m in PM:
        o[K(p, m)] = dstat(df, p, m)
    for a, b in (("SPT", "FIFO"), ("SRPT", "RR-10")):
        for m in ("AF", "AS"):
            o[f"{a}/{b}|{m}"] = dstat(df, (a, b), m)
    o["gap_SEPT/FIFO|AF"] = gap(df, "SEPT/FIFO")
    o["gap_SERPT/RR-10|AF"] = gap(df, "SERPT/RR-10")
    b = df[(df.policy == "FIFO") & (df.condition == "A0")]
    o["FIFO_AF_A0_median"] = float(b.AF.median())
    o["chi_real"] = float(b.chi_real.mean())
    o["n_exhausted"] = int(b.exhausted.sum())
    o["geomean_R"] = {
        k: dict(A0=geomR(df, p, m, "A0"), A3_star=geomR(df, p, m, "A3_star"))
        for p, m in PM
        for k in [K(p, m)]
    }
    return o


# Equity by job size: rerun the engine with per-invocation output (same method as
# report_extra.rerun_equity), instances 5001-5100, seed 31
def _rerun(arg):
    inst, label = arg
    from faasburst import run as R, instance as I, arrivals as A
    from faasburst.io import write_input, run_engine, read_output

    ch = R._chain(inst, 20)
    d = I.instance_data(ch, 0.9)
    al = FR["alpha_star"] if label == "A3_star" else None
    g = A.generate(d, "A3" if al else "A0", 31, alpha=al, c2star=None)
    uf, f = np.unique(g["f"], return_inverse=True)
    out = []
    with tempfile.TemporaryDirectory() as td:
        ip = os.path.join(td, "in.bin")
        op = os.path.join(td, "o.bin")
        write_input(ip, g["r"], f.astype(np.int32), g["p"], d["m"])
        for pol, kw in R.POL4:
            s, _ = run_engine(ip, pol, out_inv=op, **kw)
            o = read_output(op)
            F, p = o["F"], o["p"]
            n = len(p)
            S = F / np.maximum(p, 1.0)
            order = np.argsort(p, kind="stable")
            dec = np.empty(n, int)
            dec[order] = (np.arange(n) * 10) // n
            k1 = int(np.ceil(0.01 * n))
            top = order[-k1:]
            out.append(
                dict(
                    instance=inst,
                    cond=label,
                    policy=pol if pol != "RR" else f"RR-{int(kw['quantum'])}",
                    AF=float(F.mean()),
                    AS=float(S.mean()),
                    AF_engine=s["AF"],
                    AS_engine=s["AS"],
                    S_dec=[float(S[dec == k].mean()) for k in range(10)],
                    S_top1=float(S[top].mean()),
                )
            )
    return out


def equity(main, nproc=4):
    t0 = time.time()
    tasks = [(i, c) for i in range(5001, 5101) for c in ("A0", "A3_star")]
    with ProcessPoolExecutor(nproc) as ex:
        rows = [r for rs in ex.map(_rerun, tasks) for r in rs]
    df = pd.DataFrame(rows)
    sm = main[(main.seed == 31)]
    mx = 0.0
    for r in rows:
        c = sm[
            (sm.instance == r["instance"])
            & (sm.condition == r["cond"])
            & (sm.policy == r["policy"])
        ]
        assert len(c) == 1
        mx = max(
            mx,
            abs(r["AF"] - c.iloc[0].AF) / c.iloc[0].AF,
            abs(r["AS"] - c.iloc[0].AS) / c.iloc[0].AS,
        )
    assert mx < 1e-9, mx
    res = dict(
        status="ok",
        max_rel_diff_vs_summary=mx,
        seed=31,
        instances="5001-5100",
        runtime_s=time.time() - t0,
        table={},
    )
    for (pol, cond), g in df.groupby(["policy", "cond"]):
        Sd = np.array(g.S_dec.tolist())
        res["table"][f"{pol}|{cond}"] = dict(
            S_decile_median=[float(v) for v in np.median(Sd, 0)],
            S_top1pct_median=float(g.S_top1.median()),
            n=int(len(g)),
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--skip-rerun", action="store_true", help="skip the engine rerun for equity_by_size"
    )
    a = ap.parse_args()
    T0 = time.time()
    cm = rd("out/confirm100/main/summary.csv")
    rep = rd("out/tier0_rep/summary.csv")
    rep = rep[rep.chi == 0.9]
    t0 = rd("out/tier0/summary.csv")
    t0 = t0[t0.chi == 0.9]
    out = dict(
        meta=dict(
            n_boot=NBOOT,
            boot_seed=0,
            margin=MARGIN,
            delta_primary=DNEW,
            delta_original=DOLD,
            pilot=S100["delta"]["pilot"],
            n_instances=100,
            instances="5001-5100",
            seeds=[31, 32],
            definitions=(
                "D_i = log R_i(cond) - log R_i(A0), R = data-driven / baseline metric, mean over "
                "seeds per instance; Dbar mean over instances; bootstrap percentile 95% of "
                "instances"
            ),
        )
    )
    out["main100"] = main_block(cm, "n100")
    out["replication"] = main_block(rep, "rep")
    out["first_run_tier0_20"] = {
        K(p, m): dict(
            Dbar=dstat(t0, p, m)["Dbar"],
            R_A0=geomR(t0, p, m, "A0"),
            R_A3star=geomR(t0, p, m, "A3_star"),
        )
        for p, m in PM
    }
    # realised c2hat and peak share per level (A0 and A3), main run
    fifo = cm[cm.policy == "FIFO"]
    out["c2hat_realised"] = {
        c: float(fifo[fifo.condition == c].arr_c2hat_ratio_all.mean()) for c in ["A0"] + LEVELS
    }
    t1 = An.table1(cm, "SEPT/FIFO")
    out["peak1s"] = {c: float(r.peak1s) for c, r in t1.iterrows()}
    out["figure_data"] = dict(
        x_c2hat_realised=out["c2hat_realised"],
        delta=DNEW,
        combos={
            k: {c: out["main100"]["dose"][k][c] for c in LEVELS} for k in out["main100"]["dose"]
        },
    )
    # absolute medians over runs (instance x seed), as in report_values.py
    med = lambda df, pol, m, c: float(df[(df.policy == pol) & (df.condition == c)][m].median())
    out["abs_median"] = {
        f"{c}|{p}": dict(AF=med(cm, p, "AF", c), AS=med(cm, p, "AS", c))
        for c in ("A0", "A3_star")
        for p in ("FIFO", "SEPT", "SPT", "RR-10", "SERPT", "SRPT")
    }
    out["abs_median_pct_rise_AF"] = {
        p: 100 * (out["abs_median"][f"A3_star|{p}"]["AF"] / out["abs_median"][f"A0|{p}"]["AF"] - 1)
        for p in ("FIFO", "SEPT", "SPT", "RR-10", "SERPT", "SRPT")
    }
    dist = {}
    for est, orc in (("SEPT", "SPT"), ("SERPT", "SRPT")):
        R = An.ratio_table(cm, (est, orc), "AF")
        g = R.groupby("condition").R.median()
        dist[f"{est}/{orc}"] = dict(A0=float(g["A0"]), A3_star=float(g["A3_star"]))
    out["distance_median_AF"] = dist
    out["decomposition"] = {
        f"{a_}/{b_}|{m}": dstat(cm, (a_, b_), m)
        for a_, b_ in (
            ("SEPT", "FIFO"),
            ("SPT", "FIFO"),
            ("SEPT", "SPT"),
            ("SERPT", "RR-10"),
            ("SRPT", "RR-10"),
            ("SERPT", "SRPT"),
        )
        for m in ("AF", "AS")
    }
    out["robustness_RR100"] = {m: dstat(cm, ("SERPT", "RR-100"), m) for m in ("AF", "AS")}
    # RQ3 cells
    ls = rd("out/confirm100/ls/summary.csv")
    m50 = rd("out/confirm100/m50/summary.csv")
    d3 = rd("out/confirm100/m3040/summary.csv")
    ld = lambda n: rd(f"out/confirm100/{n}/summary.csv")
    cells = {
        "nested0.70": ld("nested07"),
        "mixfixed0.70": ld("mf07"),
        "mixfixed0.75": ld("ls075"),
        "nested0.80": ld("nested08"),
        "mixfixed0.80": ls[np.isclose(ls.scale_to, 0.80)],
        "mixfixed0.825": ld("ls0825"),
        "mixfixed0.85": ls[np.isclose(ls.scale_to, 0.85)],
        "main0.90_m20": cm[cm.condition.isin(["A0", "A3_star"])],
        "nested1.00": ld("chi10"),
        "m10": ld("m10"),
        "m30": d3[d3.m == 30],
        "m40": d3[d3.m == 40],
        "m50": m50[m50.m == 50],
    }
    out["rq3"] = {k: per_cell(v) for k, v in cells.items()}
    q = pd.read_csv(C / "queueing.csv")
    qf = json.load(open(C / "queueing_fit.json"))["combos"]["SEPT/FIFO|AF"]
    out["queueing"] = dict(
        fit=qf["fit"],
        fit_with0825=qf["fit_with0825"],
        load_cross=qf["load_cross_100"],
        load_cross_with0825=qf["load_cross_100_with0825"],
        old_fit=qf["old"],
        old_load_cross=qf["load_cross_20"],
        x_FIFO_AF_median={r.key: float(r.x1_FIFO_AF_median) for r in q.itertuples()},
    )
    # tail of the longest-function decile at chi=1.0
    c10 = ld("chi10")
    d = c10[
        (c10.m == 20)
        & c10.policy.isin(["FIFO", "SEPT", "SERPT"])
        & c10.condition.isin(["A0", "A3_star"])
    ]
    g = (
        d.groupby(["condition", "policy", "instance"])[["F99_top", "AF_top", "max_waiting"]]
        .mean()
        .groupby(["condition", "policy"])
        .median()
    )
    out["tail_top_decile_chi1.0"] = {
        f"{c}|{p}": {k: float(v) for k, v in r.items()} for (c, p), r in g.iterrows()
    }
    t = out["tail_top_decile_chi1.0"]
    out["tail_ratio_vs_FIFO_A3star"] = {
        p: t[f"A3_star|{p}"]["F99_top"] / t["A3_star|FIFO"]["F99_top"] for p in ("SEPT", "SERPT")
    }
    out["equity_by_size"] = {"skipped": True} if a.skip_rerun else equity(cm)
    out["meta"]["runtime_s"] = time.time() - T0
    json.dump(out, open(C / "report_values_c100.json", "w"), indent=1)
    print("ok", f"{out['meta']['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
