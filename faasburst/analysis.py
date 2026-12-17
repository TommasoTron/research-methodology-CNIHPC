"""Analysis: ratios R, per-instance effects D_i(alpha), D-bar, delta and the decision rule as a pure function."""
import numpy as np
import pandas as pd

PAIRS = {"SEPT/FIFO": ("SEPT", "FIFO"), "SERPT/RR-10": ("SERPT", "RR-10")}
METRICS = ("AF", "AS")


def _den_policy(pair):
    return PAIRS[pair][1] if isinstance(pair, str) else pair[1]


def ratio_table(df, pair, metric, key=("instance", "seed", "condition")):
    """R = metric(num) / metric(den) for every (instance, seed, condition). R < 1: the data-driven policy wins."""
    num, den = PAIRS[pair] if isinstance(pair, str) else pair
    a = df[df.policy == num].set_index(list(key))[metric]
    b = df[df.policy == den].set_index(list(key))[metric]
    out = (a / b).rename("R").reset_index()
    out["abs_diff"] = (b - a).reindex(a.index).values
    return out


def D_i(df, pair, metric, cond_level, cond_base="A0"):
    """D_i(alpha) = log R_i(cond_level) - log R_i(A0), averaged over seeds; indexed by instance."""
    R = ratio_table(df, pair, metric)
    g = R.assign(lR=np.log(R.R)).groupby(["instance", "condition"]).lR.mean().unstack()
    return (g[cond_level] - g[cond_base]).dropna()


def delta_from_pilot(D_pilot, n_main=20):
    """delta = 2 sd(D_i) / sqrt(n_main), with sd taken over the pilot instances."""
    return 2.0 * np.std(np.asarray(D_pilot), ddof=1) / np.sqrt(n_main)


def decide(Dbar, delta, dose=None, absdiff_growth=None):
    """Decision rule, applied literally. Returns (verdict, detail).

    Dbar: {(pair, metric): D-bar at alpha*} (2 pairs x 2 metrics, metric in AF/AS).
    dose: {(pair, metric): [D-bar(16), D-bar(alpha_med), D-bar(alpha*)]} (dose-response trend) or None.
    absdiff_growth: {(pair, metric): True if the absolute difference (baseline - data-driven) grows from A0 to alpha*}.
    delta: a scalar (same for all combinations) or a dict {(pair, metric): delta}; the rule stays joint but each
    combination and its dose-response check use its own delta.

    Checked in this order:
      - discordant signs between AF and AS for the same pair (one < -delta, the other > +delta): mixed outcome;
      - D-bar > +delta in at least one combination: rejected (advantage shrinks); if the absolute difference
        grows for that combination, a note is added;
      - all |D-bar| < delta: rejected (advantage unchanged);
      - all < -delta: with a dose-response that does not grow (D(a_{i+1}) < D(a_i) + delta) -> confirmed,
        otherwise mixed (non-monotone); without a dose-response -> undetermined, never "confirmed";
      - some < -delta and all others within +-delta: partially confirmed.
    """
    absdiff_growth = absdiff_growth or {}
    dl = (lambda k: delta[k]) if isinstance(delta, dict) else (lambda k: delta)
    neg = [k for k, v in Dbar.items() if v < -dl(k)]
    pos = [k for k, v in Dbar.items() if v > dl(k)]
    pairs = {k[0] for k in Dbar}
    for p in pairs:
        ks = [k for k in Dbar if k[0] == p]
        if any(k in neg for k in ks) and any(k in pos for k in ks):
            return "Esito misto (segni discordi AF/AS)", dict(pair=p, neg=neg, pos=pos)
    if pos:
        grows = any(absdiff_growth.get(k) for k in pos)
        return "Rifiutata (vantaggio che cala)", dict(
            pos=pos, abs_diff_grows=[k for k in pos if absdiff_growth.get(k)],
            note="R sale ma la differenza assoluta cresce: si riporta"
            if grows else "")
    if not neg:
        return "Rifiutata (vantaggio invariato)", {}
    if len(neg) == len(Dbar):
        if dose is None:
            return "Non determinabile: risposta puntuale a alpha* (andamento della dose-risposta assente)", dict(neg=neg)
        for k, seq in dose.items():
            if any(seq[i + 1] >= seq[i] + dl(k) for i in range(len(seq) - 1)):
                return "Esito misto (confermata solo a alpha*, dose-risposta non monotona)", dict(non_monotone=k)
        return "Confermata", dict(neg=neg)
    return "Confermata in parte", dict(neg=neg, null=[k for k in Dbar if k not in neg])


# ---------- R against covariates, RQ-a collapse, Table 1, equity ----------
def with_covariates(df):
    """Add the realised 1 s peak load (chi_real * peak/mean at 1 s), the 1 s IDC and c2hat (ratio of sums)."""
    d = df.copy()
    d["peak_load"] = d["chi_real"] * d["arr_peak1s_mean"]
    d["idc1s"] = d["arr_idc_1s"]
    d["c2hat"] = d["arr_c2hat_ratio_all"]
    return d


def r_vs_covariate(df, pair, metric, cov="c2hat", conditions=None):
    """One row per (instance, seed, condition): R and the realised covariate (c2hat, idc1s or peak_load)."""
    d = with_covariates(df)
    R = ratio_table(d, pair, metric)
    cv = (d[d.policy == _den_policy(pair)].set_index(["instance", "seed", "condition"])[cov]
          .rename("cov").reset_index())
    out = R.merge(cv, on=["instance", "seed", "condition"])
    return out if conditions is None else out[out.condition.isin(conditions)]


def collapse_A1_A3(rv, delta, cond_a="A1_star", cond_b="A3_star", n_bins=4, min_n=10):
    """Collapse criterion for A1 vs A3.

    On the covariate range [lo, hi] common to the two conditions, bins are quantiles of the pooled
    covariate; the curves collapse if in every bin the difference of the mean log R between A1 and A3
    is below delta. Bins with fewer than `min_n` runs in either condition are excluded from the verdict
    and counted in `n_excluded` (details in `excluded`); if no bin remains, collapse is None.
    Returns dict(collapse, max_abs_diff, bins, n_excluded, excluded).
    """
    a = rv[rv.condition == cond_a]
    b = rv[rv.condition == cond_b]
    if a.empty or b.empty:
        return dict(collapse=None, reason="condizione assente", max_abs_diff=np.nan, bins=[], n_excluded=0, excluded=[])
    lo, hi = max(a["cov"].min(), b["cov"].min()), min(a["cov"].max(), b["cov"].max())
    if lo >= hi:
        return dict(collapse=None, reason="nessun tratto comune di covariata", max_abs_diff=np.nan, bins=[],
                    n_excluded=0, excluded=[])
    pool = np.concatenate([a["cov"].to_numpy(), b["cov"].to_numpy()])
    pool = pool[(pool >= lo) & (pool <= hi)]
    edges = np.unique(np.quantile(pool, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = lo, hi
    res, exc = [], []
    for i in range(len(edges) - 1):
        last = i == len(edges) - 2
        sel = lambda x: x[(x["cov"] >= edges[i]) & ((x["cov"] <= edges[i + 1]) if last else (x["cov"] < edges[i + 1]))]
        ma, mb = sel(a), sel(b)
        row = dict(lo=float(edges[i]), hi=float(edges[i + 1]), n_a=len(ma), n_b=len(mb))
        if len(ma) < min_n or len(mb) < min_n:
            exc.append(row)
            continue
        res.append(dict(row, diff=float(np.log(ma.R).mean() - np.log(mb.R).mean())))
    if not res:
        return dict(collapse=None, reason=f"nessun bin con almeno {min_n} run per condizione", max_abs_diff=np.nan,
                    bins=[], n_excluded=len(exc), excluded=exc)
    m = max(abs(r["diff"]) for r in res)
    return dict(collapse=bool(m < delta), max_abs_diff=float(m), bins=res, n_excluded=len(exc), excluded=exc)


def table1(df, pair, metrics=("AF", "AS", "F99", "S99")):
    """Table 1: median R per condition on AF, AS, F99, S99, with mean c2hat, 1 s peak, H_cnt and n_eff."""
    d = df
    rows = []
    for cond in d.condition.unique():
        dc = d[d.condition == cond]
        row = dict(condition=cond)
        for m in metrics:
            row["R_" + m] = float(ratio_table(dc, pair, m).R.median())
        base = dc[dc.policy == _den_policy(pair)]
        row.update(c2hat=float(base.arr_c2hat_ratio_all.mean()), peak1s=float(base.arr_peak1s_mean.mean()),
                   H_cnt=float(base.arr_H_cnt.mean()), n_eff=float(base.arr_n_eff.mean()))
        rows.append(row)
    return pd.DataFrame(rows).set_index("condition")


def equity_table(df, policies=("FIFO", "SEPT", "RR-10", "SERPT")):
    """Equity: for the decile of functions with the highest mean p, median of AF_top/AF and F99_top/F99 per condition and policy."""
    d = df[df.policy.isin(policies)].copy()
    d["AF_top_ratio"] = d.AF_top / d.AF
    d["F99_top_ratio"] = d.F99_top / d.F99
    return d.groupby(["condition", "policy"])[["AF_top_ratio", "F99_top_ratio"]].median()


def dbar(D):
    """Mean of the per-instance log ratios (log of the geometric mean of the ratios)."""
    return float(np.mean(D))


def boot_ci_median(x, n_boot=4000, seed=0):
    """95% percentile-bootstrap CI of the median (resampling instances)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def v2_criteria(df, cond="A0p", metric_pmin10=False):
    """Acceptance criteria evaluated on `df` (summary.csv) for condition `cond` (main: A0p; A0 only as sensitivity).

    Each median has a 95% bootstrap CI over instances; `ok` refers to the point value (no relaxed tolerance).
    AS uses pmin = 1 ms (column AS); with metric_pmin10=True it uses AS_pmin10 (sensitivity).
    Criterion 4 has no prescribed threshold: here SERPT/SRPT <= 1.5 on the median of AF and AS.
    """
    d = df[df.condition == cond]
    asc = "AS_pmin10" if metric_pmin10 else "AS"

    def vals(num, den, m):
        m = asc if m == "AS" else m
        return ratio_table(d, (num, den), m).R.to_numpy()

    def med(num, den, m):
        return float(np.median(vals(num, den, m)))

    def ci(num, den, m):
        return boot_ci_median(vals(num, den, m))

    out = {"condition": cond, "AS_definition": "AS_pmin10 (pmin=10 ms)" if metric_pmin10 else "AS con pmin=1 ms"}
    grp = {"nonpre": ("FIFO", ["FIFO", "SEPT", "SPT"]), "pre": ("RR-10", ["RR-10", "SERPT", "SRPT"])}
    ok1 = True
    order = {}
    for g, (base, pols) in grp.items():
        for m in METRICS:
            order[(g, m)] = sorted(pols, key=lambda p: med(p, base, m))
        ok1 &= order[(g, "AF")] == order[(g, "AS")]
    out["c1_same_order_AF_AS"] = dict(ok=bool(ok1), order={f"{k[0]}/{k[1]}": v for k, v in order.items()})

    def crit(num, den, m, **kw):
        v = med(num, den, m)
        lo, hi = ci(num, den, m)
        a, b = kw["accepted"]
        return dict(value=v, ci95=[lo, hi], ok=bool(a <= v <= b), ci_overlaps_accepted=bool(hi >= a and lo <= b), **kw)

    out["c2_median_R_AF_pre"] = crit("SERPT", "RR-10", "AF", ref=1 / 1.4, accepted=[0.51, 0.95])
    out["c3a_R_AF_nonpre"] = crit("SEPT", "FIFO", "AF", ref_interval=[1 / 10, 1 / 6], accepted=[1 / 20, 1 / 3])
    out["c3b_R_AS_pre"] = crit("SERPT", "RR-10", "AS", ref=1 / 2.6, accepted=[1 / 5.2, 1 / 1.3])
    out["c3c_R_AS_nonpre"] = crit("SEPT", "FIFO", "AS", ref_interval=[1 / 100, 1 / 50], accepted=[1 / 200, 1 / 25])
    a, s = med("SERPT", "SRPT", "AF"), med("SERPT", "SRPT", "AS")
    out["c4_SERPT_near_SRPT"] = dict(AF_ratio=a, AF_ci95=ci("SERPT", "SRPT", "AF"), AS_ratio=s,
                                     AS_ci95=ci("SERPT", "SRPT", "AS"), threshold=1.5, ok=bool(a <= 1.5 and s <= 1.5))
    out["all_ok"] = bool(all(v["ok"] for k, v in out.items() if isinstance(v, dict) and "ok" in v))
    out["medians"] = {f"{n}/{d_}/{m}": med(n, d_, m)
                      for n, d_ in (("SEPT", "FIFO"), ("SPT", "FIFO"), ("SERPT", "RR-10"), ("SRPT", "RR-10"))
                      for m in ("AF", "AS", "F99", "S99")}
    return out


def estimator_distance(df, pairs=(("SEPT", "SPT"), ("SERPT", "SRPT")), metric="AF", cov="c2hat", conditions=None):
    """Does burstiness degrade the estimate rather than the scheduling?

    Distance from the oracle D = metric(estimator) / metric(oracle) (>= 1) for each (instance, seed, condition)
    against the realised covariate (c2hat, idc1s, peak_load). Returns (table, per-pair summary with the slope
    of log D against the covariate and the Spearman correlation).
    """
    from scipy import stats
    d = with_covariates(df)
    rows = []
    summ = {}
    for est, orc in pairs:
        R = ratio_table(d, (est, orc), metric).rename(columns={"R": "dist"})
        cv = d[d.policy == orc].set_index(["instance", "seed", "condition"])[cov].rename("cov").reset_index()
        t = R.merge(cv, on=["instance", "seed", "condition"])
        t["pair"] = f"{est}/{orc}"
        if conditions is not None:
            t = t[t.condition.isin(conditions)]
        rows.append(t)
        if len(t) > 2:
            sl = np.polyfit(t["cov"], np.log(t["dist"]), 1)[0]
            rho = stats.spearmanr(t["cov"], t["dist"]).correlation
            summ[f"{est}/{orc}"] = dict(slope_logdist_per_cov=float(sl), spearman=float(rho), n=int(len(t)))
    return pd.concat(rows, ignore_index=True), summ


# ---------- One-sided test, TOST, Holm ----------
def t_greater(x, delta):
    """One-sided t test of H0: mu <= delta against H1: mu > delta (x = Delta_i). Returns (t, raw p, n)."""
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    t = (x.mean() - delta) / (x.std(ddof=1) / np.sqrt(n))
    return float(t), float(stats.t.sf(t, n - 1)), int(n)


def tost(x, delta, level=0.90):
    """TOST equivalence within +-delta (H0: |mu| >= delta). p = max(p_lower, p_upper); t-based CI of the mean."""
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    p_lo = float(stats.t.sf((m + delta) / se, n - 1))
    p_hi = float(stats.t.cdf((m - delta) / se, n - 1))
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return dict(p=max(p_lo, p_hi), p_lower=p_lo, p_upper=p_hi, ci=[float(m - h), float(m + h)], mean=float(m), n=int(n))


def holm(pvals, alpha=0.05):
    """Holm-Bonferroni. pvals: dict name -> p. Returns name -> (adjusted p, rejected at level alpha); adjusted p is monotone, capped at 1."""
    names = sorted(pvals, key=lambda k: pvals[k])
    m = len(names)
    out = {}
    run = 0.0
    for r, k in enumerate(names):
        run = max(run, min(1.0, (m - r) * pvals[k]))
        out[k] = (run, bool(run < alpha))
    return out
