"""Duration model and instance selection.

Default: six percentiles (p0, p1, p25, p50, p75, p100) and a single forward pass over the permutation (Alg. 4).
Legacy variant (seven percentiles, archived in out/archive_7pct): FAASBURST_PCT6=0 and FAASBURST_SELECT=rescan.
"""
import json, numpy as np, pandas as pd
from faasburst import ROOT, durations as D, instance as I, run as R


def test_pct6_is_default_and_matches_paper_formula(monkeypatch):
    row = np.array([[1.0, 2.0, 10.0, 20.0, 40.0, 90.0, 100.0]])   # p0,p1,p25,p50,p75,p99,p100
    u = np.array([0.0, 0.005, 0.01, 0.13, 0.5, 0.625, 0.75, 0.875, 0.99, 0.999])
    rows = np.tile(row, (len(u), 1))
    monkeypatch.delenv("FAASBURST_PCT6", raising=False)
    d6 = D.invert(rows, u)       # default
    monkeypatch.setenv("FAASBURST_PCT6", "0")
    d7 = D.invert(rows, u)                 # legacy
    xs = [0, .01, .25, .5, .75, 1.0]
    ys = [1, 2, 10, 20, 40, 100]   # without p99
    assert np.allclose(d6, np.round(np.interp(u, xs, ys) * 1024) / 1024)
    xs7 = [0, .01, .25, .5, .75, .99, 1.0]
    ys7 = [1, 2, 10, 20, 40, 90, 100]
    assert np.allclose(d7, np.round(np.interp(u, xs7, ys7) * 1024) / 1024)
    assert d6[-1] != d7[-1] and d6[8] != d7[8]
    monkeypatch.setenv("FAASBURST_PCT6", "1")
    assert np.array_equal(D.invert(rows, u), d6)   # "1" is still accepted


def test_forward_selection_is_default_load_in_band(monkeypatch):
    monkeypatch.delenv("FAASBURST_SELECT", raising=False)
    ch = I.build_chain(3)
    cap = ch.m * ch.T * I.MIN_MS
    prev = None
    for chi in I.GRID:
        lv = ch.levels[chi]
        assert lv["exhausted"] or chi - 1e-12 <= lv["chi_real"] <= (1 + I.EPS) * chi + 1e-12
        if prev is not None:
            assert set(map(int, prev)) <= set(map(int, lv["rows"]))
        prev = lv["rows"]
    monkeypatch.setenv("FAASBURST_SELECT", "rescan")
    I.build_chain(3)   # legacy variant is valid (verify_chain runs inside)


def test_legacy_env_reproduces_archived_numbers(monkeypatch):
    """A small V2 instance (instance 1, chi=0.9, A0p, seed 1, FIFO) run with the legacy environment reproduces the archived seven-percentile summary."""
    arc = pd.read_csv(ROOT / "out/archive_7pct/v2/summary.csv")
    a = arc[(arc.instance == 1) & (arc.condition == "A0p") & (arc.policy == "FIFO")].iloc[0]
    monkeypatch.setenv("FAASBURST_PCT6", "0")
    monkeypatch.setenv("FAASBURST_SELECT", "rescan")
    t = dict(tier="V2", instance=1, chi=0.9, cond="A0p", label="A0p", seed=1, policies=[("FIFO", {})])
    r = R.run_task(t)[0]
    assert r["chi_real"] == a.chi_real and r["day"] == a.day and r["t1"] == a.t1 and r["n"] == a.n
    assert abs(r["AF"] - a.AF) <= 1e-9 * a.AF
    monkeypatch.delenv("FAASBURST_PCT6")
    monkeypatch.delenv("FAASBURST_SELECT")
    r2 = R.run_task(t)[0]
    assert r2["chi_real"] != a.chi_real or r2["AF"] != a.AF      # the default is a different model
