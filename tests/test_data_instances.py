"""Tests for durations.py and instance.py on the real preprocessed trace data (out/data, one file per day)."""
import numpy as np, pytest
from faasburst import data, durations as D, instance as I


def test_cdf_D9_reproduces_the_seven_percentiles(monkeypatch):
    monkeypatch.setenv("FAASBURST_PCT6", "0")   # legacy seven-percentile model (the default has six, see test_fifo_variants.py)
    c, pct, keys = data.load(1)
    rows = np.nonzero((np.diff(pct, axis=1) > 0).all(1))[0][:50]   # functions with strictly increasing percentiles
    for j in rows:
        got = D.invert(np.tile(pct[j], (7, 1)), D.LEVELS)             # F^-1 at levels 0, 1, 25, 50, 75, 99, 100 %
        assert np.max(np.abs(got - pct[j])) <= 1 / 2048 + 1e-9        # up to the 2^-10 quantisation
        mid = D.invert(np.tile(pct[j], (6, 1)), (D.LEVELS[:-1] + D.LEVELS[1:]) / 2)  # midpoint of each segment = mean of its endpoints (linear)
        assert np.max(np.abs(mid - (pct[j][:-1] + pct[j][1:]) / 2)) <= 1 / 2048 + 1e-9
    # sample: empirical percentiles match the trace percentiles
    j = rows[0]
    u = np.random.default_rng(0).random(400000)
    p = D.invert(np.tile(pct[j], (len(u), 1)), u)
    emp = np.percentile(p, [1, 25, 50, 75, 99])
    span = pct[j][-1] - pct[j][0]
    assert np.max(np.abs(emp - pct[j][1:6])) < 0.02 * span + 1 / 1024


def test_seed_D4_deterministic_and_replica_independent():
    c, pct, keys = data.load(1)
    fh = D.func_hash(keys[:20])
    a = D.sample(fh[:5], pct[:5], 1, np.array([10, 11, 12, 13, 14]), np.array([0, 1, 2, 3, 4]))
    b = D.sample(fh[:5], pct[:5], 1, np.array([10, 11, 12, 13, 14]), np.array([0, 1, 2, 3, 4]))
    assert np.array_equal(a, b)
    u = D.uniform_p(fh[0], 1, 10, np.arange(1000))
    assert len(np.unique(u)) == 1000 and 0 <= u.min() and u.max() < 1
    assert not np.array_equal(D.uniform_p(fh[0], 1, 10, 0), D.uniform_p(fh[0], 2, 10, 0))   # the day changes the seed
    assert not np.array_equal(D.uniform_p(fh[0], 1, 10, 0), D.uniform_p(fh[1], 1, 10, 0))
    assert abs(u.mean() - 0.5) < 0.05
    # p is a property of the trace: two instances of the same chain at different chi give the same p for the same (function, minute, index)
    ch = I.build_chain(2)
    from faasburst import arrivals as A
    g1 = A.generate(I.instance_data(ch, 0.7), "A0", 1)
    g2 = A.generate(I.instance_data(ch, 0.9), "A0", 77)
    key = lambda g: {(int(f), int(m), int(i)): p for f, m, i, p in zip(g["f"], g["minute"], g["idx"], g["p"])}
    # function indices are local to the level: compare through the trace row
    r1 = ch.rows(0.7)
    r2 = ch.rows(0.9)
    pos2 = {int(r): k for k, r in enumerate(r2)}
    k1 = key(g1)
    k2 = key(g2)
    n = 0
    for (f, m, i), p in list(k1.items())[:2000]:
        if (pos2[int(r1[f])], m, i) in k2:
            assert k2[(pos2[int(r1[f])], m, i)] == p
            n += 1
    assert n > 500


def test_quantization_2_pow_minus_10():
    c, pct, keys = data.load(2)
    fh = D.func_hash(keys[:50])
    k = np.arange(5000) % 50
    p = D.sample(fh[k], pct[k], 2, np.arange(5000) % 1440, np.arange(5000) // 50)
    assert np.array_equal(p * 1024, np.round(p * 1024)) and p.min() >= 0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_chain_nested_load_in_range_and_target(seed):
    ch = I.build_chain(seed)
    cap = ch.m * ch.T * I.MIN_MS
    prev = set()
    for chi in I.GRID:
        lv = ch.levels[chi]
        assert not lv["exhausted"]
        assert chi <= lv["chi_real"] <= 1.02 * chi + 1e-12
        rows = set(map(int, lv["rows"]))
        assert prev <= rows
        prev = rows
    # the reported load equals the recomputed sum of p (independent of the block-wise construction)
    for chi in (0.08, 0.9):
        L = I.function_loads(ch.day, ch.t1, ch.T, ch.rows(chi)).sum()
        assert abs(L / cap - ch.levels[chi]["chi_real"]) < 1e-9
    # instance built from the trace counts: the load of instance_data matches (A0: p from the hash seed)
    from faasburst import arrivals as A
    d = I.instance_data(ch, 0.4)
    g = A.generate(d, "A0", 5)
    assert abs(g["p"].sum() / cap - ch.levels[0.4]["chi_real"]) < 1e-9


def test_chain_deterministic_given_seed():
    a = I.build_chain(4)
    b = I.build_chain(4)
    assert (a.day, a.t1) == (b.day, b.t1) and all(np.array_equal(a.rows(c), b.rows(c)) for c in I.GRID)
    assert I.build_chain(5).t1 != a.t1 or I.build_chain(5).day != a.day
