"""Instance generation (Alg. 4 of the base paper) with nested chains.

A chain is (day, window [T1, T2) of T = 30 min, permutation of the functions), fixed by the instance seed.
All load levels chi of the grid are built by walking the SAME permutation: a function j is accepted if
L + L_j <= (1 + eps) * chi * m * T, and the walk stops as soon as L >= chi * m * T (or the set is exhausted).
Hence instance(chi_i) is a subset of instance(chi_{i+1}) by construction and the realised load lies in
[chi, (1 + eps) chi] unless the set is exhausted.
The load L_j is the sum of p(i) over the invocations of j, using the trace counts N_kj.
"""
import os
from dataclasses import dataclass, field
import numpy as np
from . import data, durations as D

LOW_GRID = (0.02, 0.03, 0.05)   # low levels built separately (independent first-fit, not nested in GRID)
GRID = [0.08, 0.15, 0.25, 0.4, 0.7, 0.9, 1.0]
EPS = 0.02
T_MIN = 30
M = 20
MIN_MS = 60000.0
_DAYCACHE = {}


def day_tables(day):
    if day not in _DAYCACHE:
        c, p, k = data.load(day)
        _DAYCACHE[day] = (c, p, k, D.func_hash(k))
    return _DAYCACHE[day]


def function_loads(day, t1, T, rows):
    """CPU load (ms) of each function row in `rows` over the window [t1, t1+T) minutes."""
    c, pct, _, fh = day_tables(day)
    out = np.zeros(len(rows))
    for a, j in enumerate(rows):
        cnt = c[j, t1:t1 + T].astype(np.int64)
        tot = int(cnt.sum())
        if tot == 0:
            continue
        minute = np.repeat(np.arange(t1, t1 + T), cnt)
        starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        k = np.arange(tot) - np.repeat(starts, cnt)
        out[a] = D.sample(np.full(tot, fh[j]), np.tile(pct[j], (tot, 1)), day, minute, k).sum()
    return out


@dataclass
class Chain:
    seed: int; day: int; t1: int; T: int; m: int; perm: np.ndarray; grid: list
    levels: dict = field(default_factory=dict)  # chi -> dict(rows, load, chi_real, exhausted)

    def rows(self, chi):
        return self.levels[chi]["rows"]


def build_chain(seed, m=M, T=T_MIN, grid=GRID, eps=EPS, day=None, t1=None):
    rng = np.random.default_rng([seed, 20261119])
    day = int(rng.integers(1, 15)) if day is None else day
    t1 = int(rng.integers(0, 1440 - T + 1)) if t1 is None else t1
    c, pct, _, fh = day_tables(day)
    cand = np.nonzero(c[:, t1:t1 + T].sum(1) > 0)[0]
    perm = rng.permutation(cand)
    ch = Chain(seed, day, t1, T, m, perm, list(grid))
    cap = m * T * MIN_MS
    Lj = {}  # per-function loads, computed in blocks following the permutation order
    accepted = []
    acc_set = set()
    L = 0.0
    computed = 0
    # default: a single forward pass over the permutation; FAASBURST_SELECT=rescan restarts from the head at each level
    forward = os.environ.get("FAASBURST_SELECT") != "rescan"
    fpos = 0

    def ensure(upto):
        nonlocal computed
        while computed < min(upto, len(perm)):
            hi = min(len(perm), max(upto, computed + 256))
            blk = perm[computed:hi]
            for j, l in zip(blk, function_loads(day, t1, T, blk)):
                Lj[int(j)] = l
            computed = hi
    for chi in grid:
        pos = fpos if forward else 0
        exhausted = False
        while L < chi * cap:
            if pos >= len(perm):
                exhausted = True
                break
            ensure(pos + 1)
            j = int(perm[pos])
            pos += 1
            if j in acc_set:
                continue
            if L + Lj[j] <= (1 + eps) * chi * cap:
                accepted.append(j)
                acc_set.add(j)
                L += Lj[j]
        fpos = pos
        ch.levels[chi] = dict(rows=np.array(accepted, dtype=np.int64), load=L, chi_real=L / cap, exhausted=exhausted)
    verify_chain(ch, eps)
    if grid[0] == GRID[0]:
        # low levels: independent first-fit on the same permutation (not nested in the GRID chain)
        for chi in LOW_GRID:
            acc = []
            L = 0.0
            pos = 0
            while L < chi * cap and pos < len(perm):
                ensure(pos + 1)
                j = int(perm[pos])
                pos += 1
                if L + Lj[j] <= (1 + eps) * chi * cap:
                    acc.append(j)
                    L += Lj[j]
            ch.levels[chi] = dict(rows=np.array(acc, dtype=np.int64), load=L, chi_real=L / cap, exhausted=L < chi * cap)
    return ch


def verify_chain(ch, eps=EPS):
    prev = None
    for chi in ch.grid:
        lv = ch.levels[chi]
        assert lv["exhausted"] or chi - 1e-12 <= lv["chi_real"] <= (1 + eps) * chi + 1e-12, (chi, lv["chi_real"])
        if prev is not None:
            assert set(map(int, prev)) <= set(map(int, lv["rows"])), "nesting violated"
        prev = lv["rows"]
    return True


def instance_data(ch, chi):
    """Raw data of the instance at level chi: function subset, counts [F,T], percentiles, hashes."""
    c, pct, keys, fh = day_tables(ch.day)
    rows = ch.rows(chi)
    return dict(day=ch.day, t1=ch.t1, T=ch.T, m=ch.m, rows=rows,
                counts=c[rows, ch.t1:ch.t1 + ch.T].astype(np.int64),
                pct=pct[rows], fhash=fh[rows], chi=chi, chi_real=ch.levels[chi]["chi_real"],
                exhausted=ch.levels[chi]["exhausted"])


def scale_load(d, chi_target, seed=70):
    """Exploratory: scale an instance down to load chi_target without changing its function set.

    Every invocation (f, minute, index k) gets a fixed uniform u (rng [seed, 20261125], depends only on the
    instance); those with u < s are kept, and s is found by bisection (the load is monotone in s) as the
    smallest value with load >= chi_target * m * T ms. Counts become the kept ones and durations are
    D.sample(.., k = 0..c'-1), i.e. the generator's sampler. Individual p(i) are not scaled; the per-function
    counts are. The expected load is s times the original and the function mix is unchanged in expectation.
    """
    c = d["counts"]
    F, T = c.shape
    cap = d["m"] * T * MIN_MS
    N = c.ravel().astype(np.int64)
    G = len(N)
    tot = int(N.sum())
    gid = np.repeat(np.arange(G), N)
    start = np.cumsum(N) - N
    k = np.arange(tot) - start[gid]
    f = gid // T
    mn = d["t1"] + gid % T
    P = D.sample(d["fhash"][f], d["pct"][f], d["day"], mn, k)  # duration of the k-th invocation of each (f, minute)
    cs = np.concatenate([[0.0], np.cumsum(P)])  # cumulative sums, used for per-group prefix sums
    base = cs[start]
    U = np.random.default_rng([d["day"] * 1000 + seed, 20261125]).random(tot)

    def build(s):
        cn = np.bincount(gid[U < s], minlength=G)  # new counts per (f, minute)
        return cn, float((cs[start + cn] - base).sum())  # load of the first cn durations, as in generate()

    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if build(mid)[1] >= chi_target * cap:
            hi = mid
        else:
            lo = mid
    cn, L = build(hi)
    cn2 = cn.reshape(F, T)
    out = dict(d)
    out.update(counts=cn2.astype(np.int64), chi=chi_target, chi_real=L / cap, exhausted=False, scale_s=hi,
               n_funcs_kept=int((cn2.sum(1) > 0).sum()), n_funcs_orig=int(F))
    return out
