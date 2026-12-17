"""Sensitivity of the FIFO congestion result to two modelling choices: 6 vs 7 duration percentiles
(pct6) and
forward vs rescan selection (forward). Python only, the C++ engine is unchanged. Uses the current
DESIGN_FREEZE.json.

Usage: nice -n 19 python scripts/fifo_test.py <variant> [workers=4]   (variant: base, pct6, forward,
pct6_forward)
       python scripts/fifo_test.py summary                           (compare the four variants)
FIFO_OUT=<name> changes the output folder under out/ (default fifo_test; the report uses
fifo_test_alpha_new).
Writes out/<FIFO_OUT>/<variant>/{v2/summary.csv, v2/criteria_A0p.json, stage0/summary.csv,
result.json}, then summary.{json,md}.
"""

import sys, os, json, time

OUTNAME = os.environ.get("FIFO_OUT", "fifo_test")  # subfolder of out/
V = sys.argv[1]
W = int(sys.argv[2]) if len(sys.argv) > 2 else 4
os.environ["FAASBURST_PCT6"] = "1" if "pct6" in V else "0"
os.environ["FAASBURST_SELECT"] = "forward" if "forward" in V else "rescan"
import numpy as np, pandas as pd
from faasburst import ROOT, analysis as AN, run as R


def summarize(df_v2, df_s0):
    out = {}
    d = df_v2
    r = AN.v2_criteria(d, "A0p")
    out["v2_criteria_all_ok"] = r["all_ok"]
    for k in ("SEPT/FIFO/AF", "SEPT/FIFO/AS", "SERPT/RR-10/AF", "SERPT/RR-10/AS"):
        out["v2_" + k] = r["medians"][k]
    out["v2_c3a_ci95"] = r["c3a_R_AF_nonpre"]["ci95"]
    out["v2_FIFO_AF_median_ms"] = float(
        d[(d.condition == "A0p") & (d.policy == "FIFO")].AF.median()
    )
    s = df_s0
    for pair in AN.PAIRS:
        for m in AN.METRICS:
            x = AN.D_i(s, pair, m, "A3_star").to_numpy()
            out[f"D_{pair}_{m}"] = dict(
                mean=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))), n=int(len(x))
            )
    for c in ("A0", "A3_star"):
        out[f"s0_FIFO_AF_median_ms_{c}"] = float(
            s[(s.condition == c) & (s.policy == "FIFO")].AF.median()
        )
    out["s0_chi_real_range"] = [float(s.chi_real.min()), float(s.chi_real.max())]
    out["v2_chi_real_range"] = [float(d.chi_real.min()), float(d.chi_real.max())]
    out["exhausted_any"] = bool(
        d.get("exhausted", pd.Series([False])).any() or s.get("exhausted", pd.Series([False])).any()
    )
    return out


def write_summary():
    """Write summary.{json,md} comparing the four variants."""
    d = ROOT / "out" / OUTNAME
    cols = [
        ("baseline", "base"),
        ("pct6", "pct6"),
        ("forward", "forward"),
        ("pct6_forward", "pct6_forward"),
    ]
    R_ = {k: json.load(open(d / v / "result.json")) for k, v in cols}
    json.dump(R_, open(d / "summary.json", "w"), indent=1)
    fr = json.load(open(ROOT / "DESIGN_FREEZE.json"))

    def g(k, f):
        return " | ".join(f(R_[c][k]) if k in R_[c] else "-" for c, _ in cols)

    def ds(k):
        return " | ".join(f"{R_[c][k]['mean']:.3f} ({R_[c][k]['se']:.3f})" for c, _ in cols)

    L = [
        f"# Duration-model sensitivity test, rerun at alpha*={fr['alpha_star']:.3f} (current "
        "DESIGN_FREEZE.json)",
        "",
        "Columns: baseline = 7 percentiles + rescan (FAASBURST_PCT6=0 FAASBURST_SELECT=rescan); "
        "pct6 = 6 percentiles + rescan; forward = 7 percentiles + forward selection; "
        "pct6_forward = 6 percentiles + forward (the code default). V2: 20 instances, condition "
        "A0'. Stage 0: 20 instances x seeds (1, 2), chi=0.9, A0 and A3_star only, D = log R(A3*) - "
        "log R(A0), mean over 20 instances (SE = sd/sqrt(20)).",
        "",
        "| Metric | baseline | pct6 | forward | pct6_forward |",
        "|---|---|---|---|---|",
        "| V2 6/6 criteria | " + g("v2_criteria_all_ok", str) + " |",
    ]
    for k, n in (
        ("v2_SEPT/FIFO/AF", "V2 SEPT/FIFO AF"),
        ("v2_SEPT/FIFO/AS", "V2 SEPT/FIFO AS"),
        ("v2_SERPT/RR-10/AF", "V2 SERPT/RR-10 AF"),
        ("v2_SERPT/RR-10/AS", "V2 SERPT/RR-10 AS"),
        ("v2_FIFO_AF_median_ms", "V2 FIFO AF median (ms)"),
        ("s0_FIFO_AF_median_ms_A0", "S0 FIFO AF A0 (ms)"),
        ("s0_FIFO_AF_median_ms_A3_star", "S0 FIFO AF A3* (ms)"),
    ):
        L.append(f"| {n} | " + g(k, lambda x: f"{x:.4g}") + " |")
    for pair in AN.PAIRS:
        for m in AN.METRICS:
            L.append(f"| S0 D-bar {pair} {m} (SE) | " + ds(f"D_{pair}_{m}") + " |")
    L.append(
        "| S0 chi_real (range) | "
        + g("s0_chi_real_range", lambda x: f"{x[0]:.4f}-{x[1]:.4f}")
        + " |"
    )
    L.append("| no exhausted set | " + g("exhausted_any", lambda x: str(not x)) + " |")
    L += [
        "",
        "Output: out/%s/<variant>/. Commands: `FIFO_OUT=%s nice -n 19 python scripts/fifo_test.py "
        "{base|pct6|forward|pct6_forward} 4`, then `python scripts/fifo_test.py summary`. Run "
        "times are in result.json (runtime_s)." % (OUTNAME, OUTNAME),
    ]
    open(d / "summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if V == "summary":
        write_summary()
        sys.exit(0)
    base = ROOT / "out" / OUTNAME / V
    (base / "v2").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df_v2 = R.run_tasks(R.v2_tasks(20, True), str(base / "v2"), W, log=sys.stderr)
    t1 = time.time()
    json.dump(AN.v2_criteria(df_v2, "A0p"), open(base / "v2" / "criteria_A0p.json", "w"), indent=1)
    fr = json.load(open(ROOT / "DESIGN_FREEZE.json"))
    df_s0 = R.run_tasks(
        R._a0_a3star(fr, 0.9, 20, "T0", range(1, 21), (1, 2)),
        str(base / "stage0"),
        W,
        log=sys.stderr,
    )
    t2 = time.time()
    res = summarize(df_v2, df_s0)
    res["runtime_s"] = dict(v2=t1 - t0, stage0=t2 - t1)
    json.dump(res, open(base / "result.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
