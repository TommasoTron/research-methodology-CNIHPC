"""Additional analyses for the report: CIs, absolute gap and gap closure, the "ceiling" hypothesis,
the decision rule at
chi 0.7 / m 10 / m 50, equity by job-size class (engine rerun), Tier 1b selection, and the
dose-response figure data.

Reads out/*/summary.csv only, plus a deterministic rerun of faassim for the equity block
(per-invocation files go to a
temporary folder that is deleted). Writes out/report_extra.json.
Definitions as in report_values.py: D_i = log R_i(cond) - log R_i(A0), mean over seeds (analysis.D_i).
Run: nice -n 19 env PYTHONPATH=. python scripts/report_extra.py [--skip-rerun]
"""

import argparse, json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy import stats
from faasburst import ROOT, analysis as An

FR = json.load(open(ROOT / "DESIGN_FREEZE.json"))
DK = FR["delta_per_combo"]
PM = [("SEPT/FIFO", "AF"), ("SEPT/FIFO", "AS"), ("SERPT/RR-10", "AF"), ("SERPT/RR-10", "AS")]
K = lambda p, m: f"{p}|{m}"
ORACLE = {"SEPT/FIFO": "SPT", "SERPT/RR-10": "SRPT"}
S_FIXED = float(np.log(1.1))
NBOOT = 10000
LEVELS = ["A3_mild", "A3_med", "A3_star", "A3_stress"]


# statistics helpers
def boot_ci(x, stat=np.mean, n_boot=NBOOT, seed=0):
    """95% percentile bootstrap CI (resampling instances), fixed seed."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = stat(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def classify(lo, hi, s):
    if lo > s:
        return "oltre +s"
    if hi < -s:
        return "oltre -s"
    if lo >= -s and hi <= s:
        return "equivalente"
    return "indeterminato"


def verdict(dbar, deltas):
    """Joint verdict of the decision rule (without the dose-response check). dbar, deltas: dict
    combo -> value."""
    pos = [k for k in dbar if dbar[k] > deltas[k]]
    neg = [k for k in dbar if dbar[k] < -deltas[k]]
    cls = {
        k: ("oltre +delta" if k in pos else "oltre -delta" if k in neg else "dentro") for k in dbar
    }
    if pos:
        v = "respinta (una combinazione > +delta)"
    elif len(neg) == len(dbar):
        v = "supportata (tutte < -delta; dose-risposta non valutabile)"
    elif not neg:
        v = "respinta (tutte |D| < delta)"
    else:
        v = "parziale/mista"
    return v, cls


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    r, p = stats.spearmanr(x, y)
    return dict(rho=float(r), p=float(p), n=int(len(x)))


# data access
def load():
    d = {
        n: pd.read_csv(ROOT / f"out/{n}/summary.csv")
        for n in ("tier0", "tier0_rep", "tier2", "tier3", "tier1b")
    }
    S = {
        "tier0": d["tier0"][d["tier0"].chi == 0.9],
        "tier0_rep": d["tier0_rep"][d["tier0_rep"].chi == 0.9],
        "tier2_chi0.7": d["tier2"][d["tier2"].chi == 0.7],
        "tier2_chi1.0": d["tier2"][d["tier2"].chi == 1.0],
        "tier3_m10": d["tier3"][d["tier3"].m == 10],
        "tier3_m50": d["tier3"][d["tier3"].m == 50],
    }
    return d, S


def pm(df, pol, metric, cond):
    """Per-instance value: mean over seeds of the metric for (policy, condition)."""
    return df[(df.policy == pol) & (df.condition == cond)].groupby("instance")[metric].mean()


def Dser(df, pair, metric, cond):
    return An.D_i(df[df.condition.isin([cond, "A0"])], pair, metric, cond, "A0")


def geomR(df, pair, metric, cond):
    R = An.ratio_table(df, pair, metric)
    g = R.assign(lR=np.log(R.R)).groupby(["instance", "condition"]).lR.mean().unstack()
    return float(np.exp(g[cond].mean()))


def dstats(df, pair, metric, cond, with_tests=True):
    D = Dser(df, pair, metric, cond)
    n = len(D)
    lo, hi = boot_ci(D.values)
    o = dict(
        Dbar=float(D.mean()),
        se=float(D.std(ddof=1) / np.sqrt(n)),
        ci95=[lo, hi],
        n=int(n),
        n_neg=int((D < 0).sum()),
        n_pos=int((D > 0).sum()),
    )
    if with_tests:
        o["wilcoxon_p"] = float(stats.wilcoxon(D.values).pvalue)
        o["geomean_R_A0"] = geomR(df, pair, metric, "A0")
        o["geomean_R_A3"] = geomR(df, pair, metric, cond)
        dl = DK[K(pair, metric)]["delta"]
        o["delta"] = dl
        o["sesoi_fixed_s"] = classify(lo, hi, S_FIXED)
        o["sesoi_delta_k"] = classify(lo, hi, dl)
    return o


# absolute gap and gap closure
def gap_block(df, pair, metric):
    base, dd = An.PAIRS[pair][1], An.PAIRS[pair][0]
    orc = ORACLE[pair]
    o = {}
    g = {c: pm(df, base, metric, c) - pm(df, dd, metric, c) for c in ("A0", "A3_star")}
    dg = (g["A3_star"] - g["A0"]).dropna()
    n = len(dg)
    o["gap"] = dict(
        median_A0=float(g["A0"].median()),
        mean_A0=float(g["A0"].mean()),
        median_A3=float(g["A3_star"].median()),
        mean_A3=float(g["A3_star"].mean()),
        median_delta_gap=float(dg.median()),
        median_delta_gap_ci95=boot_ci(dg.values, np.median),
        n_gap_grows=int((dg > 0).sum()),
        n_gap_shrinks=int((dg < 0).sum()),
        n=int(n),
    )
    G = {
        c: (pm(df, base, metric, c) - pm(df, dd, metric, c))
        / (pm(df, base, metric, c) - pm(df, orc, metric, c))
        for c in ("A0", "A3_star")
    }
    dG = (G["A3_star"] - G["A0"]).dropna()
    o["gap_closure"] = dict(
        oracle=orc,
        median_G_A0=float(G["A0"].median()),
        median_G_A3=float(G["A3_star"].median()),
        median_delta_G=float(dG.median()),
        median_delta_G_ci95=boot_ci(dG.values, np.median),
        n_G_up=int((dG > 0).sum()),
        n_G_down=int((dG < 0).sum()),
        n=int(len(dG)),
    )
    return o


# ceiling hypothesis
def ceiling_block(df, pair, ref_policy_for_level=None):
    """Spearman correlation of D_i(pair, AF) at alpha* with log AF_base(A0), chi_real and
    log(AF_base/AF_dd)(A0)."""
    dd, base = An.PAIRS[pair]
    D = Dser(df, pair, "AF", "A3_star")
    a_b = pm(df, base, "AF", "A0")
    a_d = pm(df, dd, "AF", "A0")
    chi = df[df.condition == "A0"].groupby("instance").chi_real.mean()
    x = pd.concat(
        [
            D.rename("D"),
            np.log(a_b).rename("logAFbase"),
            chi.rename("chi_real"),
            np.log(a_b / a_d).rename("logratio"),
        ],
        axis=1,
    ).dropna()
    return x, {
        "D_vs_log_AF_base_A0": spearman(x.D, x.logAFbase),
        "D_vs_chi_real": spearman(x.D, x.chi_real),
        "D_vs_log_AFbase_over_AFdd_A0": spearman(x.D, x.logratio),
    }


# equity by job size: deterministic engine rerun
def _rerun_task(arg):
    inst, label = arg
    from faasburst import run as R, instance as I, arrivals as A
    from faasburst.io import write_input, run_engine, read_output

    ch = R._chain(inst, 20)
    d = I.instance_data(ch, 0.9)
    al = FR["alpha_star"] if label == "A3_star" else None
    g = A.generate(d, "A3" if al else "A0", 1, alpha=al, c2star=None)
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
            Sd = [float(S[dec == k].mean()) for k in range(10)]
            Fd = [float(F[dec == k].mean()) for k in range(10)]
            k1 = int(np.ceil(0.01 * n))
            top = order[-k1:]
            cnt = np.bincount(f)
            psum = np.bincount(f, weights=g["p"])
            nz = np.nonzero(cnt)[0]
            mp = psum[nz] / cnt[nz]
            srt = np.lexsort((nz, -mp))
            kt = (len(nz) + 9) // 10
            mask = np.zeros(len(cnt), bool)
            mask[nz[srt[:kt]]] = True
            AFtop = float(F[mask[f]].mean())
            out.append(
                dict(
                    instance=inst,
                    cond=label,
                    policy=pol if pol != "RR" else f"RR-{int(kw['quantum'])}",
                    AF=float(F.mean()),
                    AS=float(S.mean()),
                    AF_engine=s["AF"],
                    AS_engine=s["AS"],
                    AF_top=AFtop,
                    AF_top_engine=s["AF_top"],
                    S_dec=Sd,
                    F_dec=Fd,
                    S_top1=float(S[top].mean()),
                    n=int(n),
                )
            )
    return out


def rerun_equity(df0, nproc=4):
    t0 = time.time()
    tasks = [(i, c) for i in range(1, 21) for c in ("A0", "A3_star")]
    _rerun_task(tasks[0])
    one = time.time() - t0
    est = one * len(tasks) / nproc
    if est > 900:
        return dict(status="STOP: stima > 15 min", estimate_s=est)
    with ProcessPoolExecutor(nproc) as ex:
        rows = [r for rs in ex.map(_rerun_task, tasks) for r in rs]
    df = pd.DataFrame(rows)
    sm = df0[(df0.seed == 1) & (df0.instance <= 20)]
    mx = dict(AF=0, AS=0, AF_top=0, AF_engine=0, AS_engine=0)
    for r in rows:
        c = sm[
            (sm.instance == r["instance"])
            & (sm.condition == r["cond"])
            & (sm.policy == r["policy"])
        ]
        assert len(c) == 1, r
        c = c.iloc[0]
        for k, ref in (
            ("AF", c.AF),
            ("AS", c.AS),
            ("AF_top", c.AF_top),
            ("AF_engine", c.AF),
            ("AS_engine", c.AS),
        ):
            mx[k] = max(mx[k], abs(r[k] - ref) / abs(ref))
    ok_main = (
        mx["AF_engine"] < 1e-9 and mx["AS_engine"] < 1e-9 and mx["AF"] < 1e-9 and mx["AS"] < 1e-9
    )
    if not ok_main:
        return dict(
            status="MISMATCH: AF/AS del rerun non coincidono col summary.csv", max_rel_diff=mx
        )
    res = dict(
        status="ok",
        max_rel_diff_vs_summary=mx,
        note_top_check=(
            "AF_top ricostruito in Python (bincount float64); max_rel_diff['AF_top'] e' il "
            "confronto con summary.csv"
        ),
        runtime_s=time.time() - t0,
        seed=1,
        instances="1-20",
        decile_definition=(
            "decili di p dei job dentro l'istanza, per rango con ordine stabile (parita' rotte per "
            "indice); top 1% = ceil(0.01 n) job con p piu' alto"
        ),
        stretch="S = F / max(p, 1 ms)",
        table={},
    )
    for (pol, cond), g in df.groupby(["policy", "cond"]):
        Sd = np.array(g.S_dec.tolist())
        Fd = np.array(g.F_dec.tolist())
        ratio = g.AF_top / g.AF
        res["table"][f"{pol}|{cond}"] = dict(
            S_decile_median=[float(v) for v in np.median(Sd, 0)],
            S_decile_q25=[float(v) for v in np.percentile(Sd, 25, 0)],
            S_decile_q75=[float(v) for v in np.percentile(Sd, 75, 0)],
            F_decile_median=[float(v) for v in np.median(Fd, 0)],
            S_top1pct_median=float(g.S_top1.median()),
            AF_top_over_AF_median=float(ratio.median()),
            AF_top_over_AF_median_summary_csv=float(
                (
                    sm[(sm.policy == pol) & (sm.condition == cond)].AF_top
                    / sm[(sm.policy == pol) & (sm.condition == cond)].AF
                ).median()
            ),
            n_instances=int(len(g)),
        )
    return res


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--skip-rerun", action="store_true", help="skip the engine rerun for equity_by_size"
    )
    ap.add_argument("--out", default=str(ROOT / "out/report_extra.json"))
    a = ap.parse_args()
    T0 = time.time()
    d, S = load()
    out = dict(
        meta=dict(
            n_boot=NBOOT,
            boot_seed=0,
            sesoi_fixed_s=S_FIXED,
            delta_per_combo={k: v["delta"] for k, v in DK.items()},
            definitions=(
                "D_i = log R_i(cond) - log R_i(A0), R = metrica data-driven / baseline, media sui "
                "seed per istanza (analysis.D_i); IC95 = bootstrap percentile sulle istanze; "
                "wilcoxon = scipy.stats.wilcoxon bilaterale"
            ),
        )
    )
    # main table
    out["main_table"] = {
        n: {K(p, m): {c: dstats(S[n], p, m, c) for c in ("A3_med", "A3_star")} for p, m in PM}
        for n in ("tier0", "tier0_rep")
    }
    # gap and gap closure
    out["gap_and_closure"] = {n: {K(p, m): gap_block(S[n], p, m) for p, m in PM} for n in S}
    # ceiling
    c4 = {}
    pooled = {}
    for pair in ("SEPT/FIFO", "SERPT/RR-10"):
        c4[pair] = {}
        for n in S:
            x, c4[pair][n] = ceiling_block(S[n], pair)
            if n in ("tier0", "tier2_chi0.7"):
                pooled[n] = x
        xp = pd.concat([pooled["tier2_chi0.7"], pooled["tier0"]])
        xs = {
            k: spearman(xp.D, xp[v])
            for k, v in (
                ("D_vs_log_AF_base_A0", "logAFbase"),
                ("D_vs_chi_real", "chi_real"),
                ("D_vs_log_AFbase_over_AFdd_A0", "logratio"),
            )
        }
        xs["warning"] = (
            "istanze 1-20 annidate: ogni istanza compare due volte (chi 0.7 e 0.9), le "
            "osservazioni non sono indipendenti; p non affidabile"
        )
        c4[pair]["pooled_chi0.7+0.9"] = xs
    c4["note"] = (
        "D_i = log R(A3*) - log R(A0) contiene -log R(A0) per costruzione: la correlazione con "
        "log(AF_base/AF_dd)(A0) e' in parte meccanica. "
        "Per SEPT/FIFO la metrica e' AF; la variabile log(AF_FIFO/AF_SEPT)(A0) = -log R(A0)."
    )
    c4["median_nf_AF_FIFO"] = {
        n: dict(
            median_nf=float(
                S[n][(S[n].policy == "FIFO") & (S[n].condition == "A0")]
                .groupby("instance")
                .nf.mean()
                .median()
            ),
            median_AF_FIFO_A0=float(pm(S[n], "FIFO", "AF", "A0").median()),
        )
        for n in ("tier2_chi0.7", "tier0")
    }
    out["ceiling"] = c4
    # decision rule in the other regimes
    c5 = {}
    for n, lv in (
        ("tier2_chi0.7", "A3_star"),
        ("tier3_m10", "A3_star"),
        ("tier3_m50", "A3_star"),
        ("tier0", "A3_med"),
        ("tier0", "A3_star"),
        ("tier0_rep", "A3_med"),
        ("tier0_rep", "A3_star"),
    ):
        db = {K(p, m): float(Dser(S[n], p, m, lv).mean()) for p, m in PM}
        v, cls = verdict(db, {K(p, m): DK[K(p, m)]["delta"] for p, m in PM})
        c5[f"{n}|{lv}"] = dict(
            Dbar=db,
            classification=cls,
            verdict=v,
            dose_response_control=(
                "assente: un solo livello di alpha (A3*), regola applicata senza controllo dose-risposta"
                if n.startswith(("tier2", "tier3"))
                else (
                    "assente nella regola semplificata (si valuta un solo livello alla volta); "
                    "la dose-risposta Tier 0 e' in figure_data"
                )
            ),
        )
    out["rule_other_regimes"] = c5
    # Tier 1b selection
    b = d["tier1b"]
    ok = sorted(b[b.condition == "A1b_star"].instance.unique())
    ex = [i for i in range(1, 21) if i not in ok]
    t0 = S["tier0"]
    h = {}
    for cond in ("A3_star", "A0"):
        H = t0[(t0.policy == "FIFO") & (t0.condition == cond)].groupby("instance").arr_H_cnt.mean()
        h[cond] = {
            g: dict(mean=float(H[ids].mean()), median=float(H[ids].median()), n=len(ids))
            for g, ids in (("matchable", ok), ("excluded", ex))
        }
        h[cond]["mannwhitney_p"] = float(stats.mannwhitneyu(H[ok], H[ex]).pvalue)
    e1c = json.load(open(ROOT / "out/tier1c/eval.json"))
    out["tier1b_selection"] = dict(
        matchable_instances=[int(i) for i in ok], excluded_instances=ex, H_cnt=h
    )
    out["tier1c"] = dict(
        source="out/tier1c/eval.json",
        n_valid=e1c["n_valid"],
        H2b=e1c["H2b"],
        verdicts={k: e1c[k] for k in ("SERPT/RR-10",)},
        combos={
            k: {q: v[q] for q in ("mean_delta", "ci95_boot", "delta", "test", "p_holm", "reject")}
            for k, v in e1c["combos"].items()
        },
    )
    # figure data
    fig = {}
    for n in ("tier0", "tier0_rep"):
        df = d[n]
        df = df[df.chi == 0.9]
        x = {
            c: float(df[(df.condition == c) & (df.policy == "FIFO")].arr_c2hat_ratio_all.mean())
            for c in LEVELS
        }
        fig[n] = dict(
            x_c2hat_realised=x,
            combos={
                K(p, m): {c: dstats(df, p, m, c, with_tests=False) for c in LEVELS} for p, m in PM
            },
        )
    fig["delta"] = {K(p, m): DK[K(p, m)]["delta"] for p, m in PM}
    out["figure_data"] = fig
    # equity by size
    out["equity_by_size"] = {"skipped": True} if a.skip_rerun else rerun_equity(d["tier0"])
    out["meta"]["runtime_s"] = time.time() - T0
    json.dump(out, open(a.out, "w"), indent=1)
    print("equity:", out["equity_by_size"].get("status", out["equity_by_size"]))
    print(f"runtime {out['meta']['runtime_s']:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
