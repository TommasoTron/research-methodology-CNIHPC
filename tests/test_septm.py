"""SEPTM (analytic mean, --fmean) and SEPTME (empirical mean).

Checks: (a) p constant per function: SEPTME == SPT and SEPTM(fmean=p) == SPT; (b) C++ == py_engine;
(c) fast == brute; (d) analytic mean == Monte Carlo of invert(); (e) FIFO/SEPT/SPT unchanged.
"""
import os, sys, tempfile
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from py_engine_check import rand_instance, compare
from faasburst.io import write_input, run_engine, read_output


def _c(r, f, p, m, pol, td, brute=False, fmean=None):
    ip = os.path.join(td, "i.bin")
    op = os.path.join(td, "o.bin")
    write_input(ip, r, f, p, m)
    run_engine(ip, pol, cores=m, out_inv=op, brute=brute, fmean=fmean)
    return read_output(op)["c"]


def test_septm_equals_spt_when_p_constant_per_function():
    rng = np.random.default_rng(7)
    for t in range(10):
        n = int(rng.integers(20, 300))
        m = int(rng.integers(1, 6))
        nf = int(rng.integers(1, 8))
        r = np.sort(rng.integers(0, max(2, n // 2), n)).astype(float)
        f = rng.integers(0, nf, n).astype(np.int32)
        pf = rng.choice([1, 2, 3, 5, 8, 13, 21, 34], nf).astype(float)
        p = pf[f]
        with tempfile.TemporaryDirectory() as td:
            cs = _c(r, f, p, m, "SPT", td)
            assert np.array_equal(_c(r, f, p, m, "SEPTME", td), cs), t
            assert np.array_equal(_c(r, f, p, m, "SEPTM", td, fmean=pf), cs), t


def test_septm_py_engine_equals_cpp():
    rng = np.random.default_rng(99)
    for t in range(8):
        n = int(rng.integers(10, 150))
        m = int(rng.integers(1, 6))
        r, f, p = rand_instance(rng, n, "int" if t % 2 else "q10")
        with tempfile.TemporaryDirectory() as td:
            rel, rm, evok = compare(r, f, p, m, "SEPTME", td)
        assert rel <= 1e-9 and rm <= 1e-9 and evok, (t, rel, rm)


def test_septm_fast_equals_brute():
    rng = np.random.default_rng(5)
    for t in range(10):
        n = int(rng.integers(10, 200))
        m = int(rng.integers(1, 6))
        r, f, p = rand_instance(rng, n, "int" if t % 2 else "q10")
        with tempfile.TemporaryDirectory() as td:
            assert np.array_equal(_c(r, f, p, m, "SEPTME", td), _c(r, f, p, m, "SEPTME", td, brute=True)), t


def test_septm_analytic_fmean_cpp_equals_py_and_brute():
    from faasburst import py_engine
    rng = np.random.default_rng(11)
    for t in range(8):
        n = int(rng.integers(10, 200))
        m = int(rng.integers(1, 6))
        r, f, p = rand_instance(rng, n, "q10")
        nf = int(f.max()) + 1
        fm = np.round(rng.exponential(4, nf) * 1024) / 1024
        with tempfile.TemporaryDirectory() as td:
            c = _c(r, f, p, m, "SEPTM", td, fmean=fm)
            assert np.array_equal(c, _c(r, f, p, m, "SEPTM", td, brute=True, fmean=fm))
        cp, _, _ = py_engine.simulate(r, f, p, m, "SEPTM", fmean=fm)
        assert np.max(np.abs(np.array(cp) - c)) <= 1e-9 * max(1.0, c.max())


def test_septm_requires_fmean():
    r = np.array([0.0, 1.0])
    f = np.array([0, 1], np.int32)
    p = np.array([1.0, 2.0])
    with tempfile.TemporaryDirectory() as td, pytest.raises(Exception):
        _c(r, f, p, 1, "SEPTM", td)


def test_analytic_mean_matches_monte_carlo():
    from faasburst import durations as D
    rng = np.random.default_rng(3)
    N = 400000
    for _ in range(4):
        row = np.sort(rng.exponential(50, 7))
        row[0] = rng.uniform(0, 5)  # percentiles 0, 1, 25, 50, 75, 99, 100
        u = rng.random(N)
        mc = D.invert(np.tile(row, (N, 1)), u).mean()
        am = float(D.analytic_mean(row[None, :])[0])
        assert abs(mc - am) <= 0.01 * am + 1e-3, (mc, am)
    row = np.array([[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]])
    assert abs(float(D.analytic_mean(row)[0]) - 3.0) < 1e-12


def test_existing_policies_unchanged_by_fmean_arg():
    rng = np.random.default_rng(21)
    r, f, p = rand_instance(rng, 120, "q10")
    nf = int(f.max()) + 1
    with tempfile.TemporaryDirectory() as td:
        for pol in ("FIFO", "SEPT", "SPT"):
            assert np.array_equal(_c(r, f, p, 3, pol, td), _c(r, f, p, 3, pol, td, fmean=np.ones(nf))), pol
