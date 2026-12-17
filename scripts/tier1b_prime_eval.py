"""Evaluation of Tier 1b' (preregistered: out/preregistration/prereg_tier1b_prime.md) ->
out/tier1c/eval.json.
Usage: PYTHONPATH=. python scripts/tier1b_prime_eval.py [DIR]   (default out/tier1c)
Delta_i = mean over seeds of log R_i(A1c_star) - log R_i(A3c_match), valid instances only (rho_i in
[0.9, 1.1] and R finite).
SEPT/FIFO: one-sided t test of Delta > delta_k; SERPT/RR-10: TOST within +-delta_k; Holm correction
over the 4 p-values, alpha 0.05.
"""

import json, sys
import numpy as np, pandas as pd
from faasburst import ROOT, analysis as An, run as RUN

FR = json.load(open(ROOT / "DESIGN_FREEZE.json"))
DELTA = {(p, m): FR["delta_per_combo"][f"{p}|{m}"]["delta"] for p in An.PAIRS for m in An.METRICS}
MIN_VALID = 30


def evaluate(df, alphas, delta=DELTA, n_boot=10000, min_valid=MIN_VALID, lo_hi=RUN.T1C_RATIO_RANGE):
    """df: stage 1+2 summary (conditions A0, A1c_star, A3c_match); alphas: {instance:
    dict(c2hat_target, alpha)}. Returns a serialisable dict."""
    rho = RUN.tier1c_ratio(df)
    insts = sorted(alphas)
    rows = []
    valid = []
    for i in insts:
        a = alphas[i]["alpha"]
        r = float(rho.get(i, np.nan))
        why = None
        if a is None:
            why = "alpha_A3 non ammesso"
        elif not np.isfinite(r):
            why = "rho non calcolabile"
        elif not (lo_hi[0] <= r <= lo_hi[1]):
            why = "rho fuori [0,9; 1,1]"
        else:
            for p, m in delta:
                R = An.ratio_table(df[df.instance == i], p, m)
                if not np.all(np.isfinite(R.R)) or not np.all(R.R > 0):
                    why = f"R non definito ({p},{m})"
        rows.append(
            dict(
                instance=i,
                c2hat_target=alphas[i]["c2hat_target"],
                alpha_A3=a,
                rho=r,
                valid=why is None,
                reason=why,
            )
        )
        if why is None:
            valid.append(i)
    rv = rho.reindex(insts).dropna()
    q = rv.quantile([0.25, 0.5, 0.75]) if len(rv) else None
    out = dict(
        prereg=RUN.T1C_PREREG + ".md",
        n_instances=len(insts),
        n_valid=len(valid),
        n_excluded=len(insts) - len(valid),
        evaluable=len(valid) >= min_valid,
        rho_summary=(
            None
            if q is None
            else dict(
                median=float(q[0.5]),
                q25=float(q[0.25]),
                q75=float(q[0.75]),
                min=float(rv.min()),
                max=float(rv.max()),
                n=int(len(rv)),
            )
        ),
        instances=rows,
        combos={},
        all_instances={},
    )
    rng = np.random.default_rng(0)
    raw = {}
    for tag, sel in (
        ("valid", valid),
        ("all_instances", [i for i in insts if alphas[i]["alpha"] is not None]),
    ):
        if len(sel) < 3:
            continue
        d = df[df.instance.isin(sel)]
        for (p, m), dl in delta.items():
            k = f"{p}|{m}"
            x = An.D_i(d, p, m, "A1c_star", "A3c_match").values
            res = dict(
                mean_delta=float(x.mean()),
                sd=float(x.std(ddof=1)),
                n=int(len(x)),
                delta=dl,
                ci95_boot=[
                    float(v)
                    for v in np.percentile(
                        [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)],
                        [2.5, 97.5],
                    )
                ],
                D_A1_vs_A0=float(An.D_i(d, p, m, "A1c_star").mean()),
                D_A3match_vs_A0=float(An.D_i(d, p, m, "A3c_match").mean()),
            )
            if p == "SEPT/FIFO":
                t, pv, _ = An.t_greater(x, dl)
                res.update(test="unilaterale Delta > +delta", t=t, p_raw=pv)
            else:
                tt = An.tost(x, dl)
                res.update(
                    test="TOST",
                    p_raw=tt["p"],
                    p_lower=tt["p_lower"],
                    p_upper=tt["p_upper"],
                    ci90=tt["ci"],
                )
            if tag == "valid":
                out["combos"][k] = res
                raw[k] = pv if p == "SEPT/FIFO" else tt["p"]
            else:
                out["all_instances"][k] = res
    if raw:
        h = An.holm(raw)
        for k, (pa, rej) in h.items():
            out["combos"][k].update(p_holm=pa, reject=rej)
    if out["evaluable"] and raw:
        n_h2b = sum(out["combos"][f"SEPT/FIFO|{m}"]["reject"] for m in An.METRICS)
        out["H2b"] = (
            "confermata"
            if n_h2b == 2
            else "confermata in parte" if n_h2b == 1 else "non confermata"
        )
        out["SERPT/RR-10"] = {
            m: (
                "equivalenza dimostrata"
                if out["combos"][f"SERPT/RR-10|{m}"]["reject"]
                else "equivalenza non dimostrata"
            )
            for m in An.METRICS
        }
    else:
        out["H2b"] = "non valutabile"
    return out


if __name__ == "__main__":
    d = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "out/tier1c")
    df = pd.read_csv(d / "summary.csv")
    al = {int(k): v for k, v in json.load(open(d / "alphas.json")).items()}
    o = evaluate(df, al)
    json.dump(o, open(d / "eval.json", "w"), indent=1, default=str)
    print(f"-> {d}/eval.json")
