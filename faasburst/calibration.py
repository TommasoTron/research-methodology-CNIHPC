"""Calibration of alpha* on the Azure 2021 trace.

Run on the 2021 trace (../data/azure2021/, outside the repository; synthetic tests in
tests/test_units_calibration_analysis.py). Expected input: CSV with columns app, func, end_timestamp,
duration (seconds); arrival = end_timestamp - duration (no negative arrivals were observed).
Usage: python -m faasburst.calibration --trace ../data/azure2021/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt --out DESIGN_FREEZE.json
"""
import argparse
import json
import numpy as np
import pandas as pd
from . import arrivals as A

K = A.K


def load_trace(path, chunksize=2_000_000):
    """Read in chunks (limited RAM); returns dict (app, func) -> sorted array of arrival times (s)."""
    acc = {}
    for ch in pd.read_csv(path, usecols=["app", "func", "end_timestamp", "duration"], chunksize=chunksize):
        ch["t"] = ch["end_timestamp"] - ch["duration"]
        for key, g in ch.groupby(["app", "func"]):
            acc.setdefault(key, []).append(g["t"].to_numpy())
    return {k: np.sort(np.concatenate(v)) for k, v in acc.items()}


def is_periodic(t, cv_thr=0.1, align_thr=0.5, align_tol=1e-3, check_alignment=True):
    """Periodic function (likely a timer): CV of the IATs < cv_thr, or more than align_thr of the arrivals
    aligned to whole seconds."""
    if len(t) < 3:
        return False
    iat = np.diff(t)
    cv = iat.std() / iat.mean() if iat.mean() > 0 else np.inf
    if cv < cv_thr:
        return True
    if check_alignment:
        fr = np.abs(t - np.round(t))
        return float(np.mean(fr < align_tol)) > align_thr
    return False


def minute_counts(t, minutes=None):
    """[n_minutes, 60] matrix of 1 s counts for the minutes with at least one arrival; returns (minute_ids, counts)."""
    m = np.floor(t / 60).astype(np.int64)
    sec = np.minimum(np.floor(t - m * 60).astype(np.int64), 59)
    ids, inv = np.unique(m, return_inverse=True)
    c = np.zeros((len(ids), 60), np.int64)
    np.add.at(c, (inv, sec), 1)
    return ids, c


def c2_per_minute(counts, Nmin=10):
    """Unbiased c2hat numerator (ddof=0) for each minute with N >= Nmin: K*IDC - (K-1); c2hat = num / (N-1)."""
    N = counts.sum(1)
    ok = N >= Nmin
    idc = counts.var(axis=1, ddof=0) / np.maximum(counts.mean(1), 1e-300)
    return N[ok], K * idc[ok] - (K - 1)


def per_function_c2(series, Nmin=10, strata=(10, 30, 100, 300, 10 ** 9)):
    """c2hat per function (ratio of sums over minutes with N >= Nmin) and by rate class."""
    rows = []
    for key, t in series.items():
        ids, c = minute_counts(t)
        N, num = c2_per_minute(c, Nmin)
        if len(N):
            rows.append((key, float(num.sum() / (N - 1).sum()), float(N.mean()), int(len(N))))
    df = pd.DataFrame(rows, columns=["key", "c2", "N_mean", "minutes"])
    df["stratum"] = pd.cut(df["N_mean"], bins=list(strata), right=False) if len(df) else []
    return df


def aggregate_c2(series, keys, Nmin_total=100):
    """c2 of an aggregate of functions: sum the 1 s counts over functions, then ratio of sums over minutes with N_tot >= Nmin_total."""
    allm = {}
    for k in keys:
        ids, c = minute_counts(series[k])
        for i, row in zip(ids, c):
            allm[i] = allm.get(i, 0) + row
    if not allm:
        return np.nan
    c = np.array(list(allm.values()))
    N, num = c2_per_minute(c, Nmin_total)
    return float(num.sum() / (N - 1).sum()) if len(N) else np.nan


def inv_H(series, keys):
    """Returns 1/H_cnt of the aggregate, where H = sum_j N_j (N_j - 1) / N^2 per minute, averaged over minutes.

    Relation: E[c2hat_A1] = c2* H N / (N - 1).
    """
    per = {}
    for k in keys:
        ids, c = minute_counts(series[k])
        for i, n in zip(ids, c.sum(1)):
            per.setdefault(i, []).append(n)
    H = [np.sum(np.array(v) * (np.array(v) - 1)) / np.sum(v) ** 2 for v in per.values() if np.sum(v) > 1]
    return 1.0 / np.mean(H) if H else np.nan


def aggregate_distribution(series, n_agg=20, n_draws=200, target_invH=None, tol=0.5, seed=0, Nmin_total=100):
    """Distribution of c2 over random aggregates of n_agg non-periodic functions.

    If target_invH is given, only aggregates with 1/H_cnt within a factor (1 + tol) of the target are kept
    (concentration similar to the instances).
    """
    rng = np.random.default_rng(seed)
    keys = list(series)
    vals = []
    for _ in range(n_draws):
        sel = [keys[i] for i in rng.choice(len(keys), size=min(n_agg, len(keys)), replace=False)]
        if target_invH is not None:
            ih = inv_H(series, sel)
            if not (target_invH / (1 + tol) <= ih <= target_invH * (1 + tol)):
                continue
        v = aggregate_c2(series, sel, Nmin_total)
        if np.isfinite(v):
            vals.append(v)
    return np.array(vals)


def instance_invH(seeds=range(1, 6), chi=0.9):
    """1/H_cnt (H per minute, averaged) of the Alg. 4 instances at `chi`: target concentration for the aggregates."""
    from . import instance as I
    Hs = []
    for sd in seeds:
        c = I.instance_data(I.build_chain(sd), chi)["counts"].astype(float)
        N = c.sum(0)
        ok = N > 0
        Hs.append(((c * (c - 1)).sum(0)[ok] / N[ok] ** 2).mean())
    return float(1.0 / np.mean(Hs))


def alpha_levels_from(c2_agg, n_boot=0, seed=0):
    """alpha_med from the median and alpha* from the 90th percentile of the aggregate c2 (exact inversion, K=60).

    Bootstrap over aggregates if n_boot > 0.
    """
    c2_agg = np.asarray(c2_agg)
    c2_agg = np.clip(c2_agg[np.isfinite(c2_agg)], 1e-6, K - 1 - 1e-6)
    med, p90 = np.median(c2_agg), np.percentile(c2_agg, 90)
    out = dict(c2_med=float(med), c2_p90=float(p90), alpha_med=A.alpha_from_c2(med), alpha_star=A.alpha_from_c2(p90))
    if n_boot:
        rng = np.random.default_rng(seed)
        b = [np.percentile(rng.choice(c2_agg, len(c2_agg)), 90) for _ in range(n_boot)]
        lo, hi = np.percentile(b, [2.5, 97.5])
        out.update(c2_p90_ci=[float(lo), float(hi)], alpha_star_ci=[A.alpha_from_c2(hi), A.alpha_from_c2(lo)])
    return out


def order_levels(alpha_med, alpha_star, mild=16.0, stress=0.25):
    """Ordering and collision rules for the alpha levels (factor 2 on alpha).

    alpha* > 16 -> mild level 64, dropped if alpha* >= 64; alpha* < 0.25 -> stress level 0.1, dropped if alpha* < 0.1.
    """
    notes = []
    if any(mild / 2 <= a <= mild * 2 for a in (alpha_med, alpha_star)):
        mild = 64.0
        notes.append("collisione: mite 16 -> 64")
    if any(stress / 2 <= a <= stress * 2 for a in (alpha_med, alpha_star)):
        stress = 0.1
        notes.append("collisione: stress 0.25 -> 0.1")
    if alpha_star > 16 and mild != 64.0:
        mild = 64.0
        notes.append("alpha*>16: mite 64")
    if alpha_star >= mild:
        mild = None
        notes.append("alpha* e' il livello piu' mite: mite eliminato (risultato nullo da dichiarare)")
    if alpha_star < 0.25 and stress == 0.25:
        stress = 0.1
        notes.append("alpha*<0.25: stress 0.1")
    if alpha_star <= 0.1 + 1e-12:
        stress = None
        notes.append("alpha*<=0.1: lo stress non c'e'")
    return dict(alpha_mild=mild, alpha_med=alpha_med, alpha_star=alpha_star, alpha_stress=stress, notes=notes)


def sensitivity(series, cv_grid=(0.05, 0.1, 0.2), align_grid=(0.3, 0.5, 0.7), check_alignment=True, **kw):
    """alpha* (p90 of the aggregate c2) for each pair of timer-filter thresholds."""
    res = []
    for cv in cv_grid:
        for al in align_grid:
            keep = {k: t for k, t in series.items() if not is_periodic(t, cv, al, check_alignment=check_alignment)}
            if len(keep) < 5:
                res.append(dict(cv=cv, align=al, n_func=len(keep), alpha_star=np.nan))
                continue
            d = aggregate_distribution(keep, **kw)
            r = alpha_levels_from(d) if len(d) else {}
            res.append(dict(cv=cv, align=al, n_func=len(keep), c2_p90=r.get("c2_p90"), alpha_star=r.get("alpha_star")))
    return res


def r_p95(alpha, minutes=20000, N_per_min=4000, block=1000, seed=0):
    """95th percentile of the 1 s peak/mean ratio, simulating `minutes` minutes of A3 at `alpha`.

    N_per_min is typical of the nodes at chi = 0.9.
    """
    rng_seed = seed
    pk = []
    for b in range(0, minutes, block):
        T = min(block, minutes - b)
        d = dict(counts=np.full((1, T), N_per_min, np.int64), fhash=np.zeros(1, np.uint64),
                 pct=np.zeros((1, 7)), day=1, t1=0)
        g = A.generate(d, "A3", rng_seed + b, alpha=alpha, with_p=False)
        c = A.bin_counts(g["r"], T, 1000.0)
        pk.append(c.max(1) / c.mean(1))
    return float(np.percentile(np.concatenate(pk), 95))


def chi_low(r95, grid=(0.02, 0.03, 0.05, 0.08, 0.15, 0.25, 0.4, 0.7, 0.9, 1.0)):
    """Largest chi in the grid with chi * r_p95 <= 0.8; 0.08 if none qualifies."""
    ok = [c for c in grid if c * r95 <= 0.8]
    return max(ok) if ok else 0.08


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", default="DESIGN_FREEZE.json")
    ap.add_argument("--no-alignment", action="store_true",
                    help="timestamps perturbed below one second: skip the alignment criterion")
    a = ap.parse_args()
    series = load_trace(a.trace)
    keep = {k: t for k, t in series.items() if not is_periodic(t, check_alignment=not a.no_alignment)}
    target = instance_invH()
    d = aggregate_distribution(keep, target_invH=target)
    lv = alpha_levels_from(d, n_boot=500)
    lev = order_levels(lv["alpha_med"], lv["alpha_star"])
    r95 = r_p95(lev["alpha_star"])
    out = dict(**{**lv, **lev}, r_p95=r95, chi_low=chi_low(r95), target_invH=target,
               sensitivity=sensitivity(series, check_alignment=not a.no_alignment, target_invH=target))
    json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
