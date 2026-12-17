"""Tests of calibration.py and analysis.py on synthetic data (the 2021 trace is not included)."""
import numpy as np, pandas as pd, pytest
from faasburst import calibration as C, analysis as AN, arrivals as A


def synth_series(alpha, n_func=12, minutes=400, rate=60, seed=1):
    """An A3 node (Dirichlet(alpha) weights w shared per minute) with n_func functions of rate `rate`/min:
    the true c2 = (K-1)/(K alpha+1), both per function (thinning) and for the aggregate."""
    d = dict(counts=np.full((n_func, minutes), rate, np.int64), fhash=np.arange(n_func, dtype=np.uint64), pct=np.zeros((n_func, 7)), day=1, t1=0)
    g = A.generate(d, "A3", seed, alpha=alpha, with_p=False)
    return {("app", f"f{j}"): g["r"][g["f"] == j] / 1000.0 for j in range(n_func)}


@pytest.mark.parametrize("alpha", [4.0, 1.0, 0.25])
def test_calibration_recovers_known_dirichlet_alpha(alpha):
    s = synth_series(alpha)
    df = C.per_function_c2(s)
    c2 = A.c2_from_alpha(alpha)
    assert abs(df.c2.median() / c2 - 1) < 0.06
    d = C.aggregate_distribution(s, n_agg=6, n_draws=40, seed=2)
    lv = C.alpha_levels_from(d)
    assert abs(lv["alpha_med"] / alpha - 1) < 0.15, lv   # ratio of sums over N >= 100: alpha_med recovered within 15%


def test_periodic_filter_excludes_timers():
    t_timer = np.arange(0, 3600, 10.0)
    rng = np.random.default_rng(0)
    t_pois = np.sort(rng.uniform(0, 3600, 500))
    t_aligned = np.sort(rng.integers(0, 3600, 500)).astype(float) + 0.0
    assert C.is_periodic(t_timer) and not C.is_periodic(t_pois)
    assert C.is_periodic(t_aligned, check_alignment=True) and not C.is_periodic(t_aligned + 0.37 * rng.random(500), check_alignment=True)
    s = {("a", "timer"): t_timer, ("a", "p"): t_pois}
    assert [k for k, t in s.items() if not C.is_periodic(t)] == [("a", "p")]


def test_per_function_c2_independent_of_rate():
    lo = C.per_function_c2(synth_series(1.0, n_func=8, rate=15, minutes=600)).c2.median()
    hi = C.per_function_c2(synth_series(1.0, n_func=8, rate=200, minutes=300)).c2.median()
    assert abs(lo / hi - 1) < 0.15


def test_order_levels_rules():
    r = C.order_levels(2.0, 0.6)
    assert r["alpha_mild"] == 16.0 and r["alpha_stress"] == 0.25
    r = C.order_levels(10.0, 20.0)
    assert r["alpha_mild"] == 64.0   # collision and alpha* > 16
    r = C.order_levels(100.0, 80.0)
    assert r["alpha_mild"] is None
    r = C.order_levels(0.3, 0.2)
    assert r["alpha_stress"] == 0.1
    r = C.order_levels(0.2, 0.08)
    assert r["alpha_stress"] is None


def test_chi_low_rule():
    assert C.chi_low(1.95) == 0.4 and C.chi_low(3.3) == 0.15 and C.chi_low(6.8) == 0.08 and C.chi_low(100) == 0.08
    assert C.chi_low(10.0) == 0.08 and C.chi_low(14.985) == 0.05 and C.chi_low(30.0) == 0.02 and C.chi_low(100) == 0.08


def test_sensitivity_runs():
    s = synth_series(1.0, n_func=10, minutes=200)
    s[("a", "timer")] = np.arange(0, 12000, 10.0)
    r = C.sensitivity(s, n_agg=3, n_draws=10)
    assert len(r) == 9 and all(x["n_func"] >= 5 for x in r)


def mk_df(effect, n=20, seed=0, noise=0.02):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for cond, e in (("A0", 0.0), ("A3_star", effect)):
            base = {"FIFO": 100.0, "RR-10": 80.0}
            for pol, den in (("SEPT", "FIFO"), ("SERPT", "RR-10")):
                for metric in ("AF", "AS"):
                    rows.append(dict(instance=i, seed=1, condition=cond, policy=den, **{metric: base[den]}, **{m: np.nan for m in ("AF", "AS") if m != metric}))
                    rows.append(dict(instance=i, seed=1, condition=cond, policy=pol, **{metric: base[den] * 0.5 * np.exp(e + noise * rng.standard_normal())}, **{m: np.nan for m in ("AF", "AS") if m != metric}))
    df = pd.DataFrame(rows)
    return df.groupby(["instance", "seed", "condition", "policy"], as_index=False).first()


def test_D_i_and_decision_rule():
    df = mk_df(-0.3)
    D = {(p, m): AN.D_i(df, p, m, "A3_star") for p in AN.PAIRS for m in AN.METRICS}
    for v in D.values():
        assert abs(v.mean() + 0.3) < 0.03
    delta = AN.delta_from_pilot(D[("SEPT/FIFO", "AF")].iloc[:5], 20)
    assert 0 < delta < 0.05
    Db = {k: AN.dbar(v) for k, v in D.items()}
    assert AN.decide(Db, delta)[0].startswith("Non determinabile")   # without a trend: never "Confermata"
    assert AN.decide(Db, delta, dose={k: [-0.1, -0.2, -0.3] for k in Db})[0] == "Confermata"
    assert AN.decide(Db, delta, dose={k: [-0.3, -0.1, -0.3] for k in Db})[0].startswith("Esito misto")
    Dn = {k: 0.0 for k in Db}
    assert AN.decide(Dn, 0.05)[0].startswith("Rifiutata (vantaggio invariato")
    Dp = dict(Dn)
    Dp[("SEPT/FIFO", "AF")] = 0.2
    assert AN.decide(Dp, 0.05)[0].startswith("Rifiutata (vantaggio che cala")
    Dm = dict(Dp)
    Dm[("SEPT/FIFO", "AS")] = -0.2
    assert AN.decide(Dm, 0.05)[0].startswith("Esito misto (segni")
    Dpart = dict(Dn)
    Dpart[("SERPT/RR-10", "AS")] = -0.2
    assert AN.decide(Dpart, 0.05)[0] == "Confermata in parte"


def test_decide_delta_dict_equals_normalized():
    ks = [(p, m) for p in AN.PAIRS for m in AN.METRICS]
    dk = dict(zip(ks, (0.05, 0.2, 0.03, 0.3)))
    Db = dict(zip(ks, (0.1, 0.5, -0.1, -0.4)))
    dose = {k: [0.0, -0.05, v] for k, v in Db.items()}
    cases = [(Db, dose), ({k: -0.5 for k in ks}, {k: [-0.1, -0.2, -0.5] for k in ks}), ({k: -0.5 for k in ks}, {k: [-0.5, -0.1, -0.5] for k in ks}),
             (dict(zip(ks, (0.0, 0.0, -0.4, 0.0))), None), ({k: 0.0 for k in ks}, None)]
    for D, ds in cases:
        e1, _ = AN.decide(D, dk, ds)
        e2, _ = AN.decide({k: D[k] / dk[k] for k in ks}, 1.0, None if ds is None else {k: [x / dk[k] for x in ds[k]] for k in ks})
        assert e1 == e2
    # a per-combination delta changes the outcome: -0.1 is negative with delta 0.03 but not with 0.3
    Dn = {k: 0.0 for k in ks}
    Dn[("SERPT/RR-10", "AF")] = -0.1
    assert AN.decide(Dn, dk)[0] == "Confermata in parte" and AN.decide(Dn, 0.3)[0].startswith("Rifiutata (vantaggio invariato")
    # dose-response with each combination's own delta: a rise of 0.1 is allowed with delta 0.3, not with 0.03
    Dall = {k: -1.0 for k in ks}
    assert AN.decide(Dall, 0.3, {k: [-1.2, -1.1, -1.0] for k in ks})[0] == "Confermata"
    dk2 = {k: 0.3 for k in ks}
    dk2[ks[2]] = 0.03
    assert AN.decide(Dall, dk2, {k: [-1.2, -1.1, -1.0] for k in ks})[0].startswith("Esito misto")


def test_decide_positive_with_abs_growth_flagged():
    Db = {(p, m): 0.0 for p in AN.PAIRS for m in AN.METRICS}
    Db[("SEPT/FIFO", "AF")] = 0.3
    e, det = AN.decide(Db, 0.05, absdiff_growth={("SEPT/FIFO", "AF"): True})
    assert e.startswith("Rifiutata (vantaggio che cala") and det["abs_diff_grows"] and det["note"]


def mk_summary(n=60, seed=0, offset_A1=0.0):
    """Synthetic summary with covariate c2hat and R = exp(-0.1 c2hat) (common A1/A3 curve), plus an optional offset for A1."""
    rng = np.random.default_rng(seed)
    rows = []
    for cond, lo, hi in (("A0", 0.0, 0.01), ("A1_star", 0.2, 1.5), ("A3_star", 0.3, 3.7)):
        for i in range(n):
            c2 = rng.uniform(lo, hi)
            R = np.exp(-0.1 * c2 + (offset_A1 if cond == "A1_star" else 0.0))
            chi = 0.9
            for pol, f, den in (("FIFO", 1, 1), ("SEPT", R, 1), ("RR-10", 1, 1), ("SERPT", R, 1)):
                rows.append(dict(instance=i, seed=1, condition=cond, policy=pol, chi_real=chi, AF=100 * f, AS=10 * f, F99=1000 * f, S99=50 * f, AF_top=150 * f, F99_top=1500 * f,
                                 arr_peak1s_mean=1 + c2, arr_idc_1s=1 + 10 * c2, arr_c2hat_ratio_all=c2, arr_H_cnt=0.09, arr_n_eff=23.0))
    return pd.DataFrame(rows)


def test_r_vs_covariates_and_collapse():
    df = mk_summary()
    rv = AN.r_vs_covariate(df, "SEPT/FIFO", "AF", "c2hat")
    assert len(rv) == 3 * 60 and np.allclose(rv.R, np.exp(-0.1 * rv["cov"]), atol=1e-9)
    assert np.allclose(AN.r_vs_covariate(df, "SEPT/FIFO", "AF", "peak_load")["cov"], 0.9 * (1 + rv["cov"]))
    assert np.allclose(AN.r_vs_covariate(df, "SEPT/FIFO", "AF", "idc1s")["cov"], 1 + 10 * rv["cov"])
    assert AN.collapse_A1_A3(rv, delta=0.02, n_bins=2, min_n=3)["collapse"] is True                       # common curve: collapses
    rv2 = AN.r_vs_covariate(mk_summary(offset_A1=0.3), "SEPT/FIFO", "AF", "c2hat")
    r2 = AN.collapse_A1_A3(rv2, delta=0.05, n_bins=2, min_n=3)
    assert r2["collapse"] is False and r2["max_abs_diff"] > 0.25   # offset: the curves separate
    assert AN.collapse_A1_A3(rv.assign(**{"cov": rv["cov"] + np.where(rv.condition == "A1_star", 100, 0)}), 0.05)["collapse"] is None  # no common covariate range


def _rv(na, nb, off_b=0.0):
    rng = np.random.default_rng(0)
    ca = rng.uniform(0, 1, na)
    cb = rng.uniform(0, 1, nb)
    return pd.DataFrame(dict(condition=["A1"] * na + ["A3"] * nb, cov=np.r_[ca, cb], R=np.exp(-0.1 * np.r_[ca, cb] + np.r_[np.zeros(na), np.full(nb, off_b)])))


def test_collapse_quantile_bins_and_min_n():
    r = AN.collapse_A1_A3(_rv(200, 200), 0.05, "A1", "A3", n_bins=4)
    assert r["collapse"] is True and len(r["bins"]) == 4 and r["n_excluded"] == 0
    assert all(abs(x["n_a"] + x["n_b"] - 100) < 30 for x in r["bins"])          # quantile bins: roughly equal counts
    ca = np.r_[np.random.default_rng(1).uniform(0, 0.2, 3), np.random.default_rng(2).uniform(0.8, 1, 50)]   # A1 concentrated in the upper tail
    df = _rv(len(ca), 200)
    df.loc[:len(ca) - 1, "cov"] = ca
    r2 = AN.collapse_A1_A3(df, 0.05, "A1", "A3", n_bins=4, min_n=10)
    assert r2["n_excluded"] >= 1 and all(x["n_a"] >= 10 and x["n_b"] >= 10 for x in r2["bins"])
    r3 = AN.collapse_A1_A3(df, 0.05, "A1", "A3", n_bins=4, min_n=1000)
    assert r3["collapse"] is None and r3["n_excluded"] > 0 and r3["bins"] == []
    assert AN.collapse_A1_A3(_rv(200, 200, off_b=0.3), 0.05, "A1", "A3")["collapse"] is False


def test_table1_and_equity():
    df = mk_summary()
    t = AN.table1(df, "SEPT/FIFO")
    assert set(t.columns) >= {"R_AF", "R_AS", "R_F99", "R_S99", "c2hat", "peak1s", "H_cnt", "n_eff"} and abs(t.loc["A0", "R_AF"] - 1) < 0.01 and t.loc["A3_star", "R_AF"] < 1
    e = AN.equity_table(df)
    assert np.allclose(e.AF_top_ratio, 1.5) and np.allclose(e.F99_top_ratio, 1.5) and ("A3_star", "SERPT") in e.index


def test_alpha_star_recovered_with_target_invH():
    """alpha* (p90 of the aggregate c2) on a node with shared w and functions of heterogeneous rates, with the target_invH filter: within 25% of alpha."""
    alpha = 1.0
    rates = np.array([400, 200, 100, 50, 25, 12, 6, 3])
    d = dict(counts=np.repeat(rates[:, None], 600, axis=1).astype(np.int64), fhash=np.arange(8, dtype=np.uint64), pct=np.zeros((8, 7)), day=1, t1=0)
    g = A.generate(d, "A3", 11, alpha=alpha, with_p=False)
    s = {("app", f"f{j}"): g["r"][g["f"] == j] / 1000.0 for j in range(8)}
    target = C.inv_H(s, list(s))
    dist = C.aggregate_distribution(s, n_agg=4, n_draws=60, target_invH=target, tol=1.0, seed=5)
    assert len(dist) >= 5
    lv = C.alpha_levels_from(dist)
    assert abs(lv["alpha_star"] / alpha - 1) < 0.25 and lv["alpha_star"] <= lv["alpha_med"] * 1.0001 and abs(lv["alpha_med"] / alpha - 1) < 0.25
    none_filter = C.aggregate_distribution(s, n_agg=4, n_draws=60, target_invH=target * 100, tol=0.1, seed=5)
    assert len(none_filter) == 0   # an unreachable target discards everything


def test_estimator_distance_vs_c2():
    rng = np.random.default_rng(1)
    rows = []
    for cond, lo, hi in (("A0", 0, 0.01), ("A3_star", 0.3, 3.7)):
        for i in range(30):
            c2 = rng.uniform(lo, hi)
            for pol, v in (("SPT", 100.0), ("SEPT", 100.0 * (1.1 + 0.2 * c2)), ("SRPT", 80.0), ("SERPT", 80.0 * (1.05 + 0.05 * c2))):
                rows.append(dict(instance=i, seed=1, condition=cond, policy=pol, AF=v, chi_real=0.9, arr_peak1s_mean=1 + c2, arr_idc_1s=1 + c2, arr_c2hat_ratio_all=c2))
    t, s = AN.estimator_distance(pd.DataFrame(rows))
    assert set(s) == {"SEPT/SPT", "SERPT/SRPT"} and s["SEPT/SPT"]["spearman"] > 0.95 and s["SERPT/SRPT"]["spearman"] > 0.95
    assert s["SEPT/SPT"]["slope_logdist_per_cov"] > s["SERPT/SRPT"]["slope_logdist_per_cov"] > 0 and (t.dist >= 1).all()


def test_H_definition_and_A1_prediction():
    """H = sum N_j(N_j-1)/N^2 and E[c2hat_A1] = c2*H*N/(N-1) on a synthetic A1 node."""
    N = np.array([30, 10, 5, 3, 2])
    T = 800
    d = dict(counts=np.repeat(N[:, None], T, axis=1), fhash=np.arange(5, dtype=np.uint64), pct=np.zeros((5, 7)), day=1, t1=0)
    g = A.generate(d, "A1", 3, alpha=0.5, with_p=False)
    s = {("a", f"f{j}"): g["r"][g["f"] == j] / 1000.0 for j in range(5)}
    Ntot = N.sum()
    H = (N * (N - 1)).sum() / Ntot ** 2
    assert abs(1.0 / C.inv_H(s, list(s)) - H) < 1e-12
    idc, Nm = A.idc_per_minute(g["r"], T, 1000.0)
    ratio = float(np.sum(60 * idc - 59) / np.sum(Nm - 1))
    pred = A.c2_from_alpha(0.5) * H * Ntot / (Ntot - 1)
    assert abs(ratio / pred - 1) < 0.08


def test_c2_dilution_with_n_independent_functions():
    """Aggregates of n independent functions (own w) dilute c2 by a factor ~n (as A1 with equal N_j): c2_agg ~ c2/n."""
    alpha = 1.0
    c2 = A.c2_from_alpha(alpha)
    res = {}
    for n in (1, 2, 4):
        s = {}
        for j in range(n):   # distinct nodes => independent w
            d = dict(counts=np.full((1, 1500), 100, np.int64), fhash=np.zeros(1, np.uint64), pct=np.zeros((1, 7)), day=1, t1=0)
            s[("a", f"f{j}")] = A.generate(d, "A3", 40 + j, alpha=alpha, with_p=False)["r"] / 1000.0
        res[n] = C.aggregate_c2(s, list(s), Nmin_total=50)
    assert abs(res[1] / c2 - 1) < 0.1 and abs(res[2] / (c2 / 2) - 1) < 0.15 and abs(res[4] / (c2 / 4) - 1) < 0.2, res


def test_arrival_stats_H_cnt_uses_minutes_with_N_ge_2():
    from faasburst import arrivals as AR
    MS = 60000.0
    r = np.array([100.0, MS + 10, MS + 20, MS + 30, MS + 40])
    f = np.zeros(5, dtype=np.int64)
    st = AR.arrival_stats(r, f, np.ones(5), 3)
    assert abs(st["H_cnt"] - 0.75) < 1e-12      # minutes with a single arrival (and empty minutes) are excluded: 4*3/16
