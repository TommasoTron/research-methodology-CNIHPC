"""Evaluation of SEPTM (EXPLORATORY, post hoc; decisions.md, SEPTM entry).

Per part (main, mf07, m10): decomposition of D(SEPT/FIFO) (A3_star vs A0, mean of logs, as analysis.D_i):
  ordering = SPT/FIFO;  learned_vs_true_mean = SEPT/SEPTM;  within_function_variability = SEPTM/SPT
(SEPTM = ANALYTIC mean; sensitivity: SEPTME = empirical mean).
Only keys (instance, seed, label) present for ALL policies are used (dropped ones are counted).
Bootstrap: 10000 resamples of instances, seed 0, SAME indices for all components.
Checks: per-instance additivity (<= 1e-9), row-by-row regression of FIFO/SEPT/SPT against
out/confirm100/<part>, published Dbar(SEPT/FIFO AF) (only if n = 100).
Writes <dir>/summary.json.
Usage: nice -n 19 env PYTHONPATH=. python scripts/septm_eval.py [--dir out/septm] [--parts main,mf07,m10]
"""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from faasburst import ROOT, analysis as An

NBOOT = 10000
MARGIN = 0.095
POLS = ["FIFO", "SEPT", "SPT", "SEPTM", "SEPTME"]
PUBLISHED_AF = {"mf07": -0.357, "main": 0.246, "m10": 0.269}
KEY3 = ["instance", "seed", "condition"]
KEY = KEY3 + ["policy"]
# components: name -> (numerator, denominator) policy pair, for each oracle variant
COMP = {"total_SEPT_vs_FIFO": ("SEPT", "FIFO"), "ordering": ("SPT", "FIFO"),
        "learned_vs_true_mean": ("SEPT", "SEPTM"), "within_function_variability": ("SEPTM", "SPT"),
        "total_SEPT_vs_SPT": ("SEPT", "SPT"), "SEPTM_vs_FIFO": ("SEPTM", "FIFO")}
COMP_ME = {"learned_vs_true_mean_SEPTME": ("SEPT", "SEPTME"),
           "within_function_variability_SEPTME": ("SEPTME", "SPT"), "SEPTME_vs_FIFO": ("SEPTME", "FIFO")}


def Dseries(df, pair, m):
    d = df[df.condition.isin(["A3_star", "A0"])]
    return An.D_i(d, pair, m, "A3_star", "A0")


def regression(new, old):
    out = {}
    for m in ("AF", "AS"):
        a = new[new.policy.isin(["FIFO", "SEPT", "SPT"])].set_index(KEY)[m]
        b = old[old.policy.isin(["FIFO", "SEPT", "SPT"])].set_index(KEY)[m]
        j = a.index.intersection(b.index)
        rel = (a[j] - b[j]).abs() / b[j].abs().clip(lower=1e-300)
        out[m] = dict(n_compared=int(len(j)), n_new=int(len(a)),
                      max_rel_diff=float(rel.max()) if len(j) else None)
        assert len(j) == len(a) and float(rel.max()) <= 1e-12, f"regression vs confirm100 failed ({m}): {out[m]}"
    return out


def analyse(df, comps, m):
    S = pd.concat({k: Dseries(df, pr, m) for k, pr in comps.items()}, axis=1).dropna()
    n = len(S)
    idx = np.random.default_rng(0).integers(0, n, (NBOOT, n))
    X = S.values
    res = {}
    for c, k in enumerate(S.columns):
        b = X[idx, c].mean(axis=1)
        res[k] = dict(Dbar=float(X[:, c].mean()),
                      se=float(X[:, c].std(ddof=1) / np.sqrt(n)) if n > 1 else None,
                      ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                      n=int(n), n_pos=int((X[:, c] > 0).sum()), n_neg=int((X[:, c] < 0).sum()))
    return S, res


def verdict(res, a, b):
    """Component a 'carries' if |D| > 0.095 and D > half of D(SEPT/SPT); otherwise 'mixed'."""
    tot = res["total_SEPT_vs_SPT"]["Dbar"]
    out = {}
    for k in (a, b):
        d = res[k]["Dbar"]
        out[k] = "carries" if (abs(d) > MARGIN and tot > 0 and d > 0.5 * tot) else "mixed"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "out" / "septm"))
    ap.add_argument("--parts", default="main,mf07,m10")
    a = ap.parse_args()
    res = {}
    for part in a.parts.split(","):
        pth = os.path.join(a.dir, part, "summary.csv")
        if not os.path.exists(pth):
            continue
        df = pd.read_csv(pth)
        r = dict()
        cnt = df[df.policy.isin(POLS)].groupby(KEY3).policy.nunique()
        ok = cnt[cnt == len(POLS)].index
        r["keys_total"] = int(len(cnt))
        r["keys_kept"] = int(len(ok))
        r["keys_dropped"] = int(len(cnt) - len(ok))
        dfk = df.set_index(KEY3).loc[ok].reset_index()
        dfk = dfk[dfk.policy.isin(POLS)]
        r["n_instances"] = int(dfk.instance.nunique())
        sh = df[df.policy == "SEPTM"].get("share_jobs_f_le2")
        r["share_jobs_from_functions_le2_invocations"] = float(sh.mean()) if sh is not None and sh.notna().any() else None
        r["regression_vs_confirm100"] = regression(df, pd.read_csv(ROOT / "out" / "confirm100" / part / "summary.csv"))
        for m in ("AF", "AS"):
            S, rr = analyse(dfk, {**COMP, **COMP_ME}, m)
            add = (S["total_SEPT_vs_FIFO"] - S["ordering"] - S["learned_vs_true_mean"]
                   - S["within_function_variability"]).abs().max()
            addE = (S["total_SEPT_vs_FIFO"] - S["ordering"] - S["learned_vs_true_mean_SEPTME"]
                    - S["within_function_variability_SEPTME"]).abs().max()
            assert add <= 1e-9 and addE <= 1e-9, (part, m, add, addE)
            r[m] = dict(components=rr, additivity_max_abs_err=float(add), additivity_max_abs_err_SEPTME=float(addE),
                        reading=verdict(rr, "learned_vs_true_mean", "within_function_variability"),
                        reading_SEPTME=verdict(rr, "learned_vs_true_mean_SEPTME", "within_function_variability_SEPTME"))
        if r["n_instances"] == 100:
            got = round(r["AF"]["components"]["total_SEPT_vs_FIFO"]["Dbar"], 3)
            assert got == PUBLISHED_AF[part], (part, got, PUBLISHED_AF[part])
            r["published_check"] = dict(published=PUBLISHED_AF[part], got=got, ok=True)
        else:
            r["published_check"] = "not verifiable: n_instances != 100"
        res[part] = r
    json.dump(res, open(os.path.join(a.dir, "summary.json"), "w"), indent=1)
    for part, r in res.items():
        print(part, "n_inst", r["n_instances"], "keys dropped", r["keys_dropped"],
              "share<=2", r["share_jobs_from_functions_le2_invocations"],
              "regr", {m: v["max_rel_diff"] for m, v in r["regression_vs_confirm100"].items()}, r["published_check"])
        for m in ("AF", "AS"):
            print(" ", m, "additivity", r[m]["additivity_max_abs_err"], r[m]["reading"])
            for k, v in r[m]["components"].items():
                print(f"    {k:38s} Dbar {v['Dbar']:+.4f} CI [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] +{v['n_pos']}/-{v['n_neg']}")


if __name__ == "__main__":
    main()
