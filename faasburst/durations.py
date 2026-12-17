"""Job durations p(i): piecewise-linear inverse CDF through the percentiles of `function_durations_percentiles`.

The default model uses six percentiles (0, 1, 25, 50, 75, 100); p99 is dropped. p = F^-1(u), where u is
a deterministic hash of (day, function, absolute minute of the day, index k within the minute), so p is a
property of the trace, identical across chains, loads, conditions and replica seeds.
Hash: vectorised splitmix64, u uses 53 bits -> [0, 1). Durations are quantised to multiples of 2^-10 ms
so that sums are exact in double precision.
"""
import hashlib, os
import numpy as np

LEVELS = np.array([0, 1, 25, 50, 75, 99, 100]) / 100.0
LEVELS6 = np.array([0, 1, 25, 50, 75, 100]) / 100.0   # default: six percentiles, no p99 (FAASBURST_PCT6=0 -> seven)
QUANT = 1024.0
_M = np.uint64(0xFFFFFFFFFFFFFFFF)


def func_hash(keys):
    """keys: [F,3] array of strings (owner, app, function) -> stable uint64 (blake2b)."""
    out = np.empty(len(keys), dtype=np.uint64)
    for i, (o, a, f) in enumerate(keys):
        out[i] = int.from_bytes(hashlib.blake2b(f"{o}|{a}|{f}".encode(), digest_size=8).digest(), "little")
    return out


def splitmix(x):
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        z = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def uniform_p(fhash, day, minute, k):
    """Deterministic u in [0,1) for (day, function, absolute minute, index); array arguments broadcast."""
    h = splitmix(np.asarray(fhash, dtype=np.uint64) ^ splitmix(np.uint64(day)))
    h = splitmix(h ^ splitmix(np.asarray(minute, dtype=np.uint64) + np.uint64(0x1000)))
    h = splitmix(h ^ splitmix(np.asarray(k, dtype=np.uint64) + np.uint64(0x2000000)))
    return (h >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def invert(pct_rows, u):
    """pct_rows [n,7] (percentiles of each invocation's function; the p99 column is dropped by default), u [n] -> p in ms, quantised to 2^-10."""
    v = np.asarray(pct_rows, dtype=np.float64)
    lev = LEVELS
    if os.environ.get("FAASBURST_PCT6") != "0" and v.shape[1] == 7:
        v = np.delete(v, 5, axis=1)  # drop the p99 column (index 5)
        lev = LEVELS6
    v = np.maximum.accumulate(v, axis=1)  # enforce monotonicity
    idx = np.searchsorted(lev, u, side="right") - 1
    idx = np.clip(idx, 0, len(lev) - 2)
    lo = lev[idx]
    hi = lev[idx + 1]
    t = (u - lo) / (hi - lo)
    n = np.arange(len(u))
    p = v[n, idx] + t * (v[n, idx + 1] - v[n, idx])
    return np.round(p * QUANT) / QUANT


def sample(fhash, pct_rows, day, minute, k):
    return invert(pct_rows, uniform_p(fhash, day, minute, k))


def analytic_mean(pct_rows):
    """Analytic mean per function of the piecewise-linear CDF used by invert(): sum_k (l_{k+1}-l_k)(v_k+v_{k+1})/2.

    Same treatment as invert (p99 dropped by default, monotone accumulate).
    """
    v = np.asarray(pct_rows, dtype=np.float64)
    lev = LEVELS
    if os.environ.get("FAASBURST_PCT6") != "0" and v.shape[1] == 7:
        v = np.delete(v, 5, axis=1)
        lev = LEVELS6
    v = np.maximum.accumulate(v, axis=1)
    return (np.diff(lev) * (v[:, :-1] + v[:, 1:]) / 2.0).sum(axis=1)
