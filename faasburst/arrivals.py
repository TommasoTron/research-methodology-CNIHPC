"""Within-minute arrival models (A0, A0', A1, A3, R1, R2) and the arrival statistics.

All conditions start from the same trace counts N_kj and the same durations p(i); the replica seed
only affects U, the weights w and the batches.
  A0  : N_kj uniform points U in the minute (exact count, common-uniforms property).
  A0' : literal generation: IAT ~ Exp(lambda/60000) accumulated from the start of the minute, keeping
        those < 60000 (so the count is Poisson(lambda), not fixed). Extra arrivals (index >= N) use the
        same seeding scheme as p.
  A1  : an independent w ~ Dirichlet(alpha) per (function, minute); t = G^-1(U), G piecewise linear on K bins.
  A3  : a single w per (node, minute), shared by all functions (same U as A0).
  R1  : as A3 with K = 600, alpha_600 = (599 / (10 c2*) - 1) / 600.
  R2  : batches with b_k = max(1, round(1 + (N_k - 1) c2* / (K - 1))), sorted starts, sorted 10 ms arrivals.
"""
import numpy as np
from . import durations as D

K = 60
MS = 60000.0
_NEXT = np.nextafter(1.0, 0.0)


def c2_from_alpha(alpha, k=K):
    return (k - 1) / (k * alpha + 1)


def alpha_from_c2(c2, k=K):
    return ((k - 1) / c2 - 1) / k


def alpha_r1(c2star):
    return alpha_from_c2(10 * c2star, 600)


def b_batch(n, c2star, k=K):
    return np.maximum(1, np.floor(1 + (np.asarray(n, float) - 1) * c2star / (k - 1) + 0.5)).astype(np.int64)


def _rng(seed, stream, extra=0):
    return np.random.default_rng([int(seed), stream, extra])


def _group_layout(counts):
    F, T = counts.shape
    N = counts.ravel().astype(np.int64)
    gid = np.repeat(np.arange(F * T), N)
    starts = np.cumsum(N) - N
    idx = np.arange(len(gid)) - np.repeat(starts, N)
    return N, gid, idx


def base_uniforms(counts, seed):
    """U ~ uniform[0,1) per invocation, sorted within each (function, minute).

    Shared (common random numbers) by A0, A1, A3, R1, R2.
    """
    N, gid, idx = _group_layout(counts)
    U = _rng(seed, 1).random(len(gid))
    o = np.lexsort((U, gid))
    return gid, idx, U[o]


def a0_prime(counts, seed):
    """Literal Poisson process: returns gid, idx (in time order) and t in ms within the minute."""
    F, T = counts.shape
    lam = counts.ravel().astype(float)
    rng = _rng(seed, 3)
    active = np.nonzero(lam > 0)[0]
    base = np.zeros(len(lam))
    G = []
    Tt = []
    while len(active):
        l = lam[active]
        ntry = (l + 5 * np.sqrt(l) + 10).astype(np.int64)
        grp = np.repeat(active, ntry)
        e = rng.exponential(1.0, len(grp)) * (MS / lam[grp])
        cs = np.cumsum(e)
        st = np.cumsum(ntry) - ntry
        off = cs[st] - e[st]
        cum = cs - np.repeat(off, ntry) + np.repeat(base[active], ntry)
        keep = cum < MS
        G.append(grp[keep])
        Tt.append(cum[keep])
        last = cum[np.cumsum(ntry) - 1]
        base[active] = last
        active = active[last < MS]
    if not G:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    G = np.concatenate(G)
    Tt = np.concatenate(Tt)
    o = np.lexsort((Tt, G))
    G = G[o]
    Tt = Tt[o]
    cnt = np.bincount(G, minlength=len(lam))
    st = np.cumsum(cnt) - cnt
    return G, np.arange(len(G)) - st[G], Tt


def dirichlet_rows(alpha, rows, k, rng):
    g = rng.gamma(alpha, size=(rows, k))
    s = g.sum(1, keepdims=True)
    bad = (s <= 0).ravel()
    if bad.any():
        g[bad] = 1.0
        s = g.sum(1, keepdims=True)
    return g / s


def warp(U, grp, W):
    """t = G^-1(U) in [0,1), G piecewise linear with masses W[grp, :]; U in [0,1), grp is a row index of W."""
    P, k = W.shape
    cum = np.cumsum(W, axis=1)
    cum[:, -1] = 1.0
    flat = (cum + np.arange(P)[:, None]).ravel()
    q = U + grp
    b = np.searchsorted(flat, q, side="right") - grp * k
    b = np.clip(b, 0, k - 1)
    lower = np.where(b > 0, cum[grp, np.maximum(b - 1, 0)], 0.0)
    w = W[grp, b]
    t = (b + np.where(w > 0, (U - lower) / np.where(w > 0, w, 1.0), 0.0)) / k
    return np.minimum(t, _NEXT)


def generate(inst, cond, seed, alpha=None, c2star=None, with_p=True):
    """Generate arrivals for an instance (dict from instance.instance_data) under condition
    cond in A0, A0p, A1, A3, R1, R2.

    Returns dict(r, f, p, ...) sorted by r (ties: generation order), plus meta for assertions.
    """
    counts = inst["counts"]
    F, T = counts.shape
    meta = {}
    if cond == "A0p":
        gid, idx, t = a0_prime(counts, seed)
        tm = t
    else:
        gid, idx, U = base_uniforms(counts, seed)
        if cond == "A0":
            tm = U * MS
        elif cond == "A1":
            present = np.unique(gid)
            comp = np.searchsorted(present, gid)
            W = dirichlet_rows(alpha, len(present), K, _rng(seed, 2, 1))
            tm = warp(U, comp, W) * MS
        elif cond in ("A3", "R1"):
            k = K if cond == "A3" else 600
            a = alpha
            W = dirichlet_rows(a, T, k, _rng(seed, 2, 3 if cond == "A3" else 4))
            tm = warp(U, gid % T, W) * MS
        elif cond == "R2":
            tm = _r2_times(gid, U, T, c2star, seed, meta)
        else:
            raise ValueError(cond)
    j = gid // T
    kmin = gid % T
    r = kmin * MS + tm
    order = np.lexsort((np.arange(len(r)), r))
    r = r[order]
    j = j[order]
    kmin = kmin[order]
    idx = idx[order]
    out = dict(r=r, f=j.astype(np.int32), minute=kmin.astype(np.int32), idx=idx, meta=meta, T=T)
    if with_p:
        out["p"] = D.sample(inst["fhash"][j], inst["pct"][j], inst["day"], inst["t1"] + kmin, idx)
    return out


def _r2_times(gid, U, T, c2star, seed, meta):
    """Batched arrivals (R2).

    The node's arrivals in each minute, ordered by U (A0 order), are cut into consecutive batches of b_k.
    Batch starts are i.i.d. uniform and then sorted; arrivals of a batch are uniform in [start, start + 10)
    and sorted, so the A0 order is preserved within a batch.
    """
    kmin = gid % T
    t0 = kmin * MS + U * MS
    o0 = np.lexsort((np.arange(len(t0)), t0))  # A0 order (node level)
    km = kmin[o0]
    Nk = np.bincount(kmin, minlength=T)
    b = b_batch(Nk, c2star)
    start_pos = np.cumsum(Nk) - Nk
    rank = np.arange(len(km)) - start_pos[km]
    local = rank // b[km]
    nb = np.where(Nk > 0, -(-Nk // b), 0)
    boff = np.cumsum(nb) - nb
    bid = boff[km] + local
    rng_s = _rng(seed, 4)
    sv = rng_s.uniform(0, MS - 10.0, nb.sum())
    bm = np.repeat(np.arange(T), nb)
    so = np.lexsort((sv, bm))
    sv = sv[so]
    xo = _rng(seed, 5).uniform(0, 10.0, len(km))
    xs = xo[np.lexsort((xo, bid))]
    # xs is sorted by batch; arrivals are already in batch order, so the A0 order is kept within a batch
    tm_sorted = sv[bid] + xs
    tm = np.empty(len(km))
    tm[o0] = tm_sorted
    # fraction of overlapping batches (start less than 10 ms after the previous one in the same minute)
    d = np.diff(sv)
    same = bm[1:] == bm[:-1]
    meta["r2_overlap_frac"] = float(np.mean(d[same] < 10.0)) if same.any() else 0.0
    meta["r2_batches"] = int(nb.sum())
    meta["r2_b_mean"] = float(np.mean(b[Nk > 0])) if (Nk > 0).any() else 0.0
    return tm


# ---------------- statistics ----------------
def bin_counts(r, T, width_ms):
    nb = int(round(MS / width_ms))
    b = np.minimum((r // width_ms).astype(np.int64), T * nb - 1)
    return np.bincount(b, minlength=T * nb).reshape(T, nb)


def idc_per_minute(r, T, width_ms):
    """Per-minute IDC with ddof=0 variance of the bin counts; NaN where N=0."""
    c = bin_counts(r, T, width_ms)
    mean = c.mean(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c.var(axis=1, ddof=0) / mean, c.sum(1)


def c2hat_from_idc(idc, N, k=K):
    """Unbiased estimator of c^2 over one minute (ddof=0): (K IDC - (K - 1)) / (N - 1)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (k * idc - (k - 1)) / (N - 1.0)


def predicted_idc(N, alpha, k=K, H=None):
    """Expected IDC (ddof=0) for bins of 1/k minute.

    A3: H=None (single stream, N H = N - 1); A1: H = sum N_j (N_j - 1) / N^2 per minute.
    """
    N = np.asarray(N, float)
    if alpha is None:
        return np.full_like(N, 1 - 1 / k)
    NH = (N - 1) if H is None else N * np.asarray(H)
    return (1 - 1 / k) * (1 + NH / (k * alpha + 1))


def arrival_stats(r, f, p, T, c2star_ref=None):
    """Per-instance/condition statistics.

    IDC at 0.1/1/10 s (mean over minutes with N >= 2), c2hat (per-minute mean and ratio of sums over
    N >= 100), 1 s peak, H_cnt (mean over minutes with N >= 2), n_eff on the load.
    """
    out = {}
    for name, w in (("idc_0.1s", 100.0), ("idc_1s", 1000.0), ("idc_10s", 10000.0)):
        idc, N = idc_per_minute(r, T, w)
        ok = N >= 2
        out[name] = float(np.nanmean(idc[ok])) if ok.any() else np.nan
    idc1, N = idc_per_minute(r, T, 1000.0)
    ok = N >= 2
    ch = c2hat_from_idc(idc1, N)
    out["c2hat_mean"] = float(np.nanmean(ch[ok])) if ok.any() else np.nan
    ok100 = N >= 100
    out["c2hat_ratio_N100"] = (float(np.sum(60 * idc1[ok100] - 59) / np.sum(N[ok100] - 1))
                               if ok100.any() else np.nan)
    ok2 = N >= 2
    out["c2hat_ratio_all"] = (float(np.sum(60 * idc1[ok2] - 59) / np.sum(N[ok2] - 1))
                              if ok2.any() else np.nan)
    c1 = bin_counts(r, T, 1000.0)
    m = np.maximum(c1.mean(1), 1e-12)
    pk = c1.max(1) / m
    out["peak1s_mean"] = float(pk[N > 0].mean())
    out["peak1s_p95"] = float(np.percentile(pk[N > 0], 95))
    c01 = bin_counts(r, T, 100.0)
    m01 = np.maximum(c01.mean(1), 1e-12)
    out["peak0.1s_mean"] = float((c01.max(1) / m01)[N > 0].mean())
    nf = int(f.max()) + 1 if len(f) else 0
    minute = np.minimum((r // MS).astype(np.int64), T - 1)
    pf = np.bincount(minute * nf + f, minlength=T * nf).reshape(T, nf).astype(float)
    Nk = pf.sum(1)
    with_n = Nk >= 2  # H_cnt over minutes with N >= 2 (as in calibration.inv_H)
    Hk = (pf * (pf - 1)).sum(1)[with_n] / Nk[with_n] ** 2
    out["H_cnt"] = float(Hk.mean())
    sl = np.bincount(f, weights=p, minlength=nf)
    s = sl / sl.sum() if sl.sum() > 0 else sl
    out["n_eff"] = float(1.0 / np.sum(s ** 2)) if sl.sum() > 0 else np.nan
    out["n"] = int(len(r))
    out["N_mean_per_min"] = float(Nk.mean())
    return out
