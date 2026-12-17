"""Number and composition of the tasks of tiers 1-3 (runs = tasks x policies)."""
import json
from collections import Counter
from faasburst import ROOT, run as R

FR = json.load(open(ROOT / "DESIGN_FREEZE.json"))


def runs(ts):
    return sum(len(t["policies"]) for t in ts)


def test_tier3():
    ts = R.tier3_tasks(FR)
    assert len(ts) == 160 and runs(ts) == 960
    assert Counter((t["m"], t["label"]) for t in ts) == {(m, l): 40 for m in (10, 50) for l in ("A0", "A3_star")}
    assert all(t["chi"] == 0.9 and t["policies"] == R.POL6 for t in ts)
    assert {t["alpha"] for t in ts if t["cond"] == "A3"} == {FR["alpha_star"]} and {t["seed"] for t in ts} == {1, 2}


def test_tier2():
    ts = R.tier2_tasks(FR)
    assert len(ts) == 160 and runs(ts) == 960
    assert Counter((t["chi"], t["label"]) for t in ts) == {(c, l): 40 for c in (0.7, 1.0) for l in ("A0", "A3_star")}
    assert all(t["m"] == 20 for t in ts)


def test_tier1():
    ts = R.tier1_tasks(FR)
    assert len(ts) == 120 and runs(ts) == 720
    assert Counter(t["label"] for t in ts) == {"A1_mild": 40, "A1_med": 40, "A1_stress": 40}
    assert {t["alpha"] for t in ts} == {FR["alpha_mild"], FR["alpha_med"], FR["alpha_stress"]} and FR["alpha_stress"] == 0.1
    assert all(t["cond"] == "A1" and t["chi"] == 0.9 for t in ts)


def test_tier1b():
    import numpy as np
    from faasburst import arrivals as A
    al = R.tier1b_alphas()
    ts = R.tier1b_tasks(FR)
    ok = [(i, lv) for (i, lv), v in al.items() if v["alpha"] is not None]
    assert len(ts) == 2 * len(ok) and all(t["tier"] == "T1b" and t["cond"] == "A1" and t["chi"] == 0.9 and t["policies"] == R.POL6 for t in ts)
    for (i, lv), v in al.items():
        if v["alpha"] is None:
            assert v["c2_A1"] >= R.K_MAX_C2 or A.alpha_from_c2(v["c2_A1"]) < R.ALPHA_MIN_1B
        else:   # the prediction with the derived alpha reproduces the target
            assert np.isclose(A.c2_from_alpha(v["alpha"]) * v["H"] * v["N"] / (v["N"] - 1), v["target"]) and v["alpha"] >= R.ALPHA_MIN_1B
    assert {t["label"] for t in ts} == {"A1b_star", "A1b_med"} and sum(1 for t in ts if t["label"] == "A1b_med") == 40


def test_tier2mf_and_scale_load():
    """Fixed-mix tier 2 (exploratory): tasks and scale_load (load ~0.70, function set can only shrink, scale_to absent in the other tiers)."""
    from faasburst import instance as I
    ts = R.tier2mf_tasks(FR)
    assert len(ts) == 80 and all(t["scale_to"] == 0.7 and t["chi"] == 0.9 for t in ts)
    assert all("scale_to" not in t for t in R.tier2_tasks(FR))
    d = I.instance_data(R._chain(1, 20), 0.9)
    s = I.scale_load(d, 0.7)
    assert 0.7 <= s["chi_real"] < 0.71 and (s["counts"] <= d["counts"]).all() and s["counts"].shape == d["counts"].shape and s["n_funcs_kept"] <= s["n_funcs_orig"]


def test_tier2ls_and_nested08():
    """Load sweep (exploratory): 3 loads x 80 tasks, correct scale_to; defaults of --tier2mf and --tier2 unchanged."""
    ts = R.tier2ls_tasks(FR)
    assert len(ts) == 240 and runs(ts) == 1440
    assert Counter(t["scale_to"] for t in ts) == {0.75: 80, 0.80: 80, 0.85: 80} and all(t["tier"] == "T2ls" and t["chi"] == 0.9 for t in ts)
    assert len(R.tier2ls_tasks(FR, loads=(0.8,))) == 80
    mf = R.tier2mf_tasks(FR)
    assert len(mf) == 80 and all(t["tier"] == "T2mf" and t["scale_to"] == 0.7 for t in mf)
    assert {t["chi"] for t in R.tier2_tasks(FR)} == {0.7, 1.0} and len(R.tier2_tasks(FR)) == 160
    n8 = R.tier2_tasks(FR, chis=(0.8,))
    assert len(n8) == 80 and {t["chi"] for t in n8} == {0.8} and all("scale_to" not in t for t in n8)


def test_tier3b():
    """Exploratory core-count sweep m=30,40: same design as --tier3, tier T3b; --tier3 unchanged (m=10,50)."""
    ts = R.tier3b_tasks(FR)
    assert len(ts) == 160 and runs(ts) == 960 and all(t["tier"] == "T3b" and t["chi"] == 0.9 and t["policies"] == R.POL6 for t in ts)
    assert Counter((t["m"], t["label"]) for t in ts) == {(m, l): 40 for m in (30, 40) for l in ("A0", "A3_star")}
    assert {t["alpha"] for t in ts if t["cond"] == "A3"} == {FR["alpha_star"]} and {t["seed"] for t in ts} == {1, 2} and {t["instance"] for t in ts} == set(range(1, 21))
    assert {t["m"] for t in R.tier3_tasks(FR)} == {10, 50} and all(t["tier"] == "T3" for t in R.tier3_tasks(FR))
