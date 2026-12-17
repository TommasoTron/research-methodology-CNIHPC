"""Tier 1c (reverse matching, c2hat ratio, one-sided test, TOST, Holm) on synthetic cases with known results."""
import json, sys
import numpy as np, pandas as pd
from faasburst import ROOT, run as R, analysis as An, arrivals as A

sys.path.insert(0, str(ROOT / "scripts"))
import tier1b_prime_eval as E

FR = json.load(open(ROOT / "DESIGN_FREEZE.json"))


def test_tasks_stage1():
    ts = R.tier1c_stage1_tasks(FR)
    assert len(ts) == 40 * 2 * 2 and sum(len(t["policies"]) for t in ts) == 960 and R.T1C_INSTANCES == tuple(range(3001, 3041)) and R.T1C_SEEDS == (21, 22)
    assert all(t["tier"] == "T1c" and t["chi"] == 0.9 and t["policies"] == R.POL6 for t in ts)
    assert {t["alpha"] for t in ts if t["cond"] == "A1"} == {FR["alpha_star"]} and all(t["alpha"] is None for t in ts if t["cond"] == "A0")


def _stage1(c2s):  # c2s: {(instance, seed): c2hat of A1}
    return pd.DataFrame([dict(instance=i, seed=s, policy="FIFO", condition="A1c_star", arr_c2hat_ratio_all=c) for (i, s), c in c2s.items()])


def test_inverse_matching():
    df = _stage1({(1, 21): 0.4, (1, 22): 0.8, (2, 21): 0.3, (2, 22): 0.3, (3, 21): 70.0, (3, 22): 70.0, (4, 21): 40.0, (4, 22): 40.0})
    al = R.tier1c_alphas(df)
    assert abs(al[1]["c2hat_target"] - 0.6) < 1e-12 and abs(al[1]["alpha"] - ((59 / 0.6 - 1) / 60)) < 1e-12      # mean over seeds
    assert abs(A.c2_from_alpha(al[2]["alpha"]) - 0.3) < 1e-9                                                   # c2(alpha_A3) = target
    assert al[3]["alpha"] is None and al[4]["alpha"] is None                                                   # c2 >= 59 and alpha < 0.01: excluded
    ts = R.tier1c_stage2_tasks(al)
    assert {t["instance"] for t in ts} == {1, 2} and len(ts) == 4
    assert all(t["cond"] == "A3" and t["label"] == "A3c_match" and t["alpha"] == al[t["instance"]]["alpha"] for t in ts)


def _full(rho, n_seed=2):
    rows = []
    for i, r in rho.items():
        for s in range(n_seed):
            rows += [dict(instance=i, seed=s, policy="FIFO", condition="A1c_star", arr_c2hat_ratio_all=0.6),
                     dict(instance=i, seed=s, policy="FIFO", condition="A3c_match", arr_c2hat_ratio_all=0.6 * r)]
    return pd.DataFrame(rows)


def test_ratio_range():
    rho = R.tier1c_ratio(_full({1: 1.0, 2: 0.89, 3: 1.11, 4: 0.9, 5: 1.1}))
    assert np.allclose(rho.values, [1.0, 0.89, 1.11, 0.9, 1.1])
    lo, hi = R.T1C_RATIO_RANGE
    ok = [(lo <= v <= hi) for v in rho.round(12)]
    assert ok == [True, False, False, True, True]


def _rows(i, rA1, rA3, rA0, c3=1.0, s=0):
    """Synthetic rows: R(SEPT/FIFO) = R(SERPT/RR-10) = r per condition (num=r, den=1), AF=AS; c2hat A1=0.6, A3=0.6*c3."""
    rows = []
    for cond, r in (("A0", rA0), ("A1c_star", rA1), ("A3c_match", rA3)):
        for pol, v in (("SEPT", r), ("FIFO", 1.0), ("SERPT", r), ("RR-10", 1.0)):
            rows.append(dict(instance=i, seed=s, condition=cond, policy=pol, AF=v, AS=v, arr_c2hat_ratio_all=0.6 * (c3 if cond == "A3c_match" else 1.0)))
    return rows


# Fixed per-combination deltas for the synthetic test (values of the earlier seven-percentile calibration), so the test does not depend on DESIGN_FREEZE.json
D_TEST = {("SEPT/FIFO", "AF"): 0.0748, ("SEPT/FIFO", "AS"): 0.1846, ("SERPT/RR-10", "AF"): 0.0336, ("SERPT/RR-10", "AS"): 0.3040}


def test_eval_synthetic():
    rng = np.random.default_rng(1)
    n = 40
    rows = []
    alphas = {}
    for i in range(1, n + 1):
        d = 0.3 + 0.01 * rng.normal()                    # Delta = +0.3 for both pairs
        rows += _rows(i, np.exp(0.5 + d), np.exp(0.5), np.exp(0.2), c3=1.02)
        alphas[i] = dict(c2hat_target=0.6, alpha=1.6)
    o = E.evaluate(pd.DataFrame(rows), alphas, delta=D_TEST, n_boot=200)
    assert o["n_valid"] == n and o["evaluable"] and abs(o["rho_summary"]["median"] - 1.02) < 1e-9
    c = o["combos"]
    assert abs(c["SEPT/FIFO|AF"]["mean_delta"] - 0.3) < 0.01 and c["SEPT/FIFO|AF"]["reject"] and c["SEPT/FIFO|AS"]["reject"] and o["H2b"] == "confermata"
    # Delta = +0.3: not equivalent within +-0.034 (AF); equivalent within +-0.304 (AS, sd ~0.01)
    assert not c["SERPT/RR-10|AF"]["reject"] and c["SERPT/RR-10|AS"]["reject"] is True
    assert o["SERPT/RR-10"]["AF"] == "equivalenza non dimostrata" and o["SERPT/RR-10"]["AS"] == "equivalenza dimostrata"
    # H2b is not rejected if Delta = 0 (< delta_k)
    rows = []
    for i in range(1, n + 1):
        rows += _rows(i, np.exp(0.5), np.exp(0.5), np.exp(0.2))
        alphas[i] = dict(c2hat_target=0.6, alpha=1.6)
    rows = [dict(r, AF=r["AF"] * (1 + 1e-3 * (((r["instance"] * 7 + len(r["condition"])) % 7) - 3) * (r["policy"] == "SEPT"))) for r in rows]
    assert E.evaluate(pd.DataFrame(rows), alphas, delta=D_TEST, n_boot=50)["H2b"] == "non confermata"


def test_exclusion_by_rho():
    rows = []
    alphas = {}
    for i in range(1, 5):
        rows += _rows(i, 2.0, 1.0, 1.0, c3=1.3 if i == 2 else 1.0)
        alphas[i] = dict(c2hat_target=0.6, alpha=1.6)
    rows[:] = [dict(r, AF=r["AF"] * (1 + 0.01 * r["instance"] * (r["policy"] == "SEPT"))) for r in rows]
    o = E.evaluate(pd.DataFrame(rows), alphas, n_boot=50, min_valid=3)
    assert o["n_valid"] == 3 and [r["instance"] for r in o["instances"] if not r["valid"]] == [2] and o["instances"][1]["reason"].startswith("rho fuori")
    assert E.evaluate(pd.DataFrame(rows), alphas, n_boot=50, min_valid=4)["H2b"] == "non valutabile"


def test_t_greater_known():
    from scipy import stats
    x = np.array([2.0, 2.2, 1.8, 2.1, 1.9])
    t, p, n = An.t_greater(x, 1.0)
    assert abs(t - (x.mean() - 1.0) / (x.std(ddof=1) / np.sqrt(5))) < 1e-12 and p < 1e-3 and n == 5
    assert abs(An.t_greater(np.array([0.9, 1.1, 1.0, 1.0]), 1.0)[1] - 0.5) < 1e-9              # mean = delta -> p = 0.5
    assert abs(An.t_greater(x, 1.0)[1] - stats.ttest_1samp(x, 1.0, alternative="greater").pvalue) < 1e-12


def test_tost_known():
    from scipy import stats
    x = np.array([0.01, -0.02, 0.0, 0.015, -0.005, 0.0, 0.005, -0.01])
    r = An.tost(x, 0.1)
    assert r["p"] < 1e-4 and r["ci"][0] > -0.1 and r["ci"][1] < 0.1                  # clearly equivalent
    r2 = An.tost(x, 0.001)
    assert r2["p"] > 0.2                                                           # delta too narrow: not equivalent
    assert abs(r["p_lower"] - stats.ttest_1samp(x, -0.1, alternative="greater").pvalue) < 1e-12
    assert abs(r["p_upper"] - stats.ttest_1samp(x, 0.1, alternative="less").pvalue) < 1e-12
    y = x + 0.3
    assert An.tost(y, 0.1)["p"] > 0.99                                                        # mean outside the band: p ~ 1
    assert abs(An.tost(np.array([-1.0, 0.0, 1.0, 0.0]), 1.0)["p_lower"] - An.tost(np.array([-1.0, 0.0, 1.0, 0.0]), 1.0)["p_upper"]) < 1e-12   # symmetry


def test_holm_known():
    h = An.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert abs(h["d"][0] - 0.02) < 1e-12 and abs(h["a"][0] - 0.03) < 1e-12 and abs(h["c"][0] - 0.06) < 1e-12 and abs(h["b"][0] - 0.06) < 1e-12
    assert [h[k][1] for k in "abcd"] == [True, False, False, True]
    assert An.holm({"a": 0.4, "b": 0.9})["b"][0] == 0.9 and An.holm({"a": 0.3, "b": 0.9})["a"][0] == 0.6


def test_prereg_hash():
    import hashlib
    assert R.check_prereg() == hashlib.sha256((ROOT / "out/preregistration/prereg_tier1b_prime.md").read_bytes()).hexdigest()
