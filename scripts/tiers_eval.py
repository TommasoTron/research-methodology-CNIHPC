"""Evaluation of Tiers 1, 1b, 2 and 3 -> out/tier<k>/eval.json.
Usage: PYTHONPATH=. python scripts/tiers_eval.py [1|1b|2|3 ...]  (default: 1 2 3)

Tier 2 / 3: D-bar (log R(A3*) - log R(A0), mean over instances) for 2 pairs x 2 metrics at each chi
(Tier 2) or core
count m (Tier 3), with the frozen per-combination delta, compared with Tier 0 (m=20, chi=0.9);
realised load and
'exhausted' flag. Tier 1: dose-response A1 vs A3 at the same alphas (Tier 0 data merged) and the
RQ-a collapse
(analysis.collapse_A1_A3) on c2hat and the 1-s IDC. Tier 1b: see tier1b().
"""

import json, sys
import numpy as np, pandas as pd
from faasburst import ROOT, analysis as An, arrivals as A

FR = json.load(open(ROOT / "DESIGN_FREEZE.json"))
DELTA = {(p, m): FR["delta_per_combo"][f"{p}|{m}"]["delta"] for p in An.PAIRS for m in An.METRICS}
T0 = pd.read_csv(ROOT / "out/tier0/summary.csv")


def dbar_block(df, cond="A3_star"):
    out = {}
    for (p, m), dl in DELTA.items():
        D = An.D_i(df, p, m, cond)
        mean = float(D.mean())
        se = float(D.std(ddof=1) / np.sqrt(len(D)))
        out[f"{p}|{m}"] = dict(
            Dbar=mean,
            se=se,
            delta=dl,
            D_over_delta=mean / dl,
            n=int(len(D)),
            sign_neg_frac=float((D < 0).mean()),
            verdict="<-delta" if mean < -dl else (">+delta" if mean > dl else "|D|<delta"),
        )
    return out


def load_info(df):
    b = df[(df.policy == "FIFO") & (df.condition == "A0")]
    return dict(
        chi_real_mean=float(b.chi_real.mean()),
        chi_real_min=float(b.chi_real.min()),
        chi_real_max=float(b.chi_real.max()),
        n_exhausted=(
            int(b.exhausted.sum()) if "exhausted" in b and b.exhausted.notna().all() else None
        ),
        n_exhausted_note=(
            None
            if ("exhausted" in b and b.exhausted.notna().all())
            else (
                "colonna 'exhausted' assente nel summary del Tier 0 "
                "(prodotto prima che il run la registrasse): non disponibile, non zero"
            )
        ),
        n_inst_seed=int(len(b)),
        FIFO_AF_median=float(b.AF.median()),
        FIFO_max_waiting_median=float(b.max_waiting.median()),
    )


def tier23(k):
    df = pd.read_csv(ROOT / f"out/tier{k}/summary.csv")
    key, ref = ("m", 20) if k == 3 else ("chi", 0.9)
    out = {"expected_runs": len(df)}
    t0 = T0[(T0.tier == "T0") & T0.condition.isin(["A0", "A3_star"])]
    out["tier0_ref"] = dict(level={key: ref}, **{"Dbar": dbar_block(t0), "load": load_info(t0)})
    for v in sorted(df[key].unique()):
        d = df[df[key] == v]
        out[f"{key}={v}"] = dict(Dbar=dbar_block(d), load=load_info(d))
    return out


def pred_check(df):
    """Compare the predicted E[c2hat_A1] = c2(alpha) * H_cnt * N/(N-1) with the measured c2hat
    (arr_c2hat_ratio_all) on the A1 runs
    of T0/T1 (one row per instance/seed, policies share the same input). N = mean arrivals per
    minute. Returns the measured/predicted ratio per alpha.
    """
    d = df[(df.policy == "FIFO") & df.condition.str.startswith("A1_")].copy()
    d["pred"] = (
        A.c2_from_alpha(d.alpha) * d.arr_H_cnt * d.arr_N_mean_per_min / (d.arr_N_mean_per_min - 1)
    )
    d["ratio"] = d.arr_c2hat_ratio_all / d.pred
    out = {}
    for al, g in d.groupby("alpha"):
        q = g.ratio.quantile([0.25, 0.5, 0.75])
        out[f"alpha={al:g}"] = dict(
            n=int(len(g)),
            pred_mean=float(g.pred.mean()),
            meas_mean=float(g.arr_c2hat_ratio_all.mean()),
            ratio_median=float(q[0.5]),
            ratio_q25=float(q[0.25]),
            ratio_q75=float(q[0.75]),
            ratio_IQR=float(q[0.75] - q[0.25]),
        )
    return out


def tier1():
    df = pd.concat(
        [T0[T0.tier == "T0"], pd.read_csv(ROOT / "out/tier1/summary.csv")], ignore_index=True
    )
    out = dict(
        alpha_stress_used=FR["alpha_stress"],
        note="stress congelato 0,1 (il piano dice 0,25: collisione)",
        dose={},
        collapse={},
        pred_check=pred_check(df),
    )
    alphas = {
        "mild": FR["alpha_mild"],
        "med": FR["alpha_med"],
        "star": FR["alpha_star"],
        "stress": FR["alpha_stress"],
    }
    for (p, m), dl in DELTA.items():
        kk = f"{p}|{m}"
        out["dose"][kk] = {}
        for lv, al in alphas.items():
            a1, a3 = An.D_i(df, p, m, f"A1_{lv}"), An.D_i(df, p, m, f"A3_{lv}")
            out["dose"][kk][lv] = dict(
                alpha=al,
                D_A1=float(a1.mean()),
                D_A3=float(a3.mean()),
                diff_A1_minus_A3=float(a1.mean() - a3.mean()),
                delta=dl,
                diff_over_delta=float((a1.mean() - a3.mean()) / dl),
            )
        for cov in ("c2hat", "idc1s"):
            rv = An.r_vs_covariate(df, p, m, cov=cov)
            res = {}
            for lv in alphas:
                r = An.collapse_A1_A3(rv, dl, f"A1_{lv}", f"A3_{lv}")
                res[lv] = {x: r[x] for x in r if x != "bins"}
            both = rv[rv.condition.str.match(r"A[13]_")].copy()
            both["condition"] = both.condition.str[:2]
            r = An.collapse_A1_A3(both, dl, "A1", "A3")
            res["pooled"] = dict(r)
            res["pooled_min_n"] = 10
            res["mean_cov"] = {
                c: float(rv[rv.condition == c]["cov"].mean())
                for c in sorted(rv.condition.unique())
                if c[:2] in ("A1", "A3")
            }
            out["collapse"][f"{kk}|{cov}"] = res
    return out


def tier1b(n_boot=10000, min_valid=10):
    """Tier 1b (preregistered: out/preregistration/prereg_tier1b.md). Delta_i = log R_i(A1b_L) - log
    R_i(A3_L), mean over seeds, per valid instance;
    collapse if |mean| < delta_k; 95% bootstrap CI over instances (seed 0); manipulation check:
    c2hat ratio A1b/A3 per instance.
    """
    from faasburst import run as RUN

    df = pd.concat(
        [T0[T0.tier == "T0"], pd.read_csv(ROOT / "out/tier1b/summary.csv")], ignore_index=True
    )
    al = RUN.tier1b_alphas()
    rng = np.random.default_rng(0)
    out = dict(prereg="out/preregistration/prereg_tier1b.md", levels={})
    collapse = {}
    for lv in ("star", "med"):
        valid = [i for i in range(1, 21) if al[(i, lv)]["alpha"] is not None]
        b = df[(df.policy == "FIFO") & df.instance.isin(valid)]
        c = {
            k: b[b.condition == f"{k}_{lv}"].groupby("instance").arr_c2hat_ratio_all.mean()
            for k in ("A1b", "A3")
        }
        ratio = (c["A1b"] / c["A3"]).dropna()
        q = ratio.quantile([0.25, 0.5, 0.75])
        res = dict(
            n_valid=len(valid),
            n_excluded=20 - len(valid),
            evaluable=len(valid) >= min_valid,
            manipulation=dict(
                ratio_median=float(q[0.5]),
                q25=float(q[0.25]),
                q75=float(q[0.75]),
                IQR=float(q[0.75] - q[0.25]),
                n=int(len(ratio)),
                ok=bool(0.9 <= q[0.5] <= 1.1),
            ),
            combos={},
        )
        for (p, m), dl in DELTA.items():
            D = An.D_i(df[df.instance.isin(valid)], p, m, f"A1b_{lv}", f"A3_{lv}")
            x = D.values
            mean = float(x.mean())
            bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            col = bool(abs(mean) < dl)
            res["combos"][f"{p}|{m}"] = dict(
                mean_delta=mean,
                delta=dl,
                ratio=mean / dl,
                ci95=[float(lo), float(hi)],
                n=int(len(x)),
                collapses=col,
            )
            if res["evaluable"]:
                collapse[(lv, f"{p}|{m}")] = col
        out["levels"][lv] = res
    ok = all(
        out["levels"][lv]["manipulation"]["ok"]
        for lv in out["levels"]
        if out["levels"][lv]["evaluable"]
    )
    yes = sorted(f"{a}|{b}" for (a, b), v in collapse.items() if v)
    no = sorted(f"{a}|{b}" for (a, b), v in collapse.items() if not v)
    out["reading"] = (
        "non interpretabile (manipolazione fallita)"
        if not ok
        else (
            "c2hat al nodo sufficiente (esplorativo)"
            if not no
            else "non sufficiente" if not yes else "dipende dalla politica"
        )
    )
    out["collapse_yes"] = yes
    out["collapse_no"] = no
    return out


if __name__ == "__main__":
    for k in [x for x in sys.argv[1:]] or [1, 2, 3]:
        o = tier1b() if k == "1b" else tier1() if int(k) == 1 else tier23(int(k))
        k = str(k)
        json.dump(o, open(ROOT / f"out/tier{k}/eval.json", "w"), indent=1, default=str)
        print(f"Tier {k} -> out/tier{k}/eval.json")
