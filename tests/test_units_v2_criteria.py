"""Unit test of analysis.v2_criteria on a synthetic summary with known ratios."""
import numpy as np, pandas as pd
from faasburst import analysis as AN


def mk(ratios, n=20, seed=0, cond="A0p"):
    rng = np.random.default_rng(seed)
    rows = []
    base = {"FIFO": 1000.0, "RR-10": 500.0}
    for i in range(n):
        j = np.exp(0.02 * rng.standard_normal())
        for pol, f in (("FIFO", 1), ("SEPT", ratios["SEPT/FIFO"]), ("SPT", ratios["SEPT/FIFO"] * 0.5), ("RR-10", 1), ("SERPT", ratios["SERPT/RR-10"]), ("SRPT", ratios["SERPT/RR-10"] / 1.1)):
            b = base["FIFO"] if pol in ("FIFO", "SEPT", "SPT") else base["RR-10"]
            rows.append(dict(instance=i, seed=1, condition=cond, policy=pol, AF=b * f * j, AS=b * f * j * (0.01 if pol in ("SEPT", "SPT", "FIFO") else 0.5), AS_pmin10=b * f * j * (0.6 if pol in ('SERPT', 'SRPT') else 1.0), F99=1.0, S99=1.0))
    return pd.DataFrame(rows)


def test_all_ok_and_ci_fields():
    r = AN.v2_criteria(mk({"SEPT/FIFO": 0.1, "SERPT/RR-10": 0.7}))
    assert r["c2_median_R_AF_pre"]["ok"] and r["c3a_R_AF_nonpre"]["ok"] and r["c1_same_order_AF_AS"]["ok"] and r["c4_SERPT_near_SRPT"]["ok"]
    for k in ("c2_median_R_AF_pre", "c3a_R_AF_nonpre", "c3b_R_AS_pre", "c3c_R_AS_nonpre"):
        lo, hi = r[k]["ci95"]
        assert lo <= r[k]["value"] <= hi
    assert abs(r["c2_median_R_AF_pre"]["value"] - 0.7) < 0.02 and abs(r["c4_SERPT_near_SRPT"]["AF_ratio"] - 1.1) < 0.02


def test_failures_detected():
    assert not AN.v2_criteria(mk({"SEPT/FIFO": 0.1, "SERPT/RR-10": 0.99}))["c2_median_R_AF_pre"]["ok"]        # R close to 1: no advantage
    assert not AN.v2_criteria(mk({"SEPT/FIFO": 0.01, "SERPT/RR-10": 0.7}))["c3a_R_AF_nonpre"]["ok"]           # too small (< 1/20)
    r = AN.v2_criteria(mk({"SEPT/FIFO": 0.1, "SERPT/RR-10": 0.7}))
    assert r["c3c_R_AS_nonpre"]["value"] < 1 / 100 * 0.2 + 1  # sanity check
    assert not r["all_ok"] or r["c3c_R_AS_nonpre"]["ok"]


def test_pmin10_switch_changes_AS():
    a = AN.v2_criteria(mk({"SEPT/FIFO": 0.1, "SERPT/RR-10": 0.7}))
    b = AN.v2_criteria(mk({"SEPT/FIFO": 0.1, "SERPT/RR-10": 0.7}), metric_pmin10=True)
    assert a["c3b_R_AS_pre"]["value"] != b["c3b_R_AS_pre"]["value"] and "pmin=10" in b["AS_definition"]
