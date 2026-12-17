"""Hand-checked unit tests of the engine, plus fast vs brute-force comparison (literal Alg. 1)."""
import numpy as np, pytest
from faasburst.io import simulate_arrays, pct99, write_input, read_input, run_engine, read_output
import tempfile, os


def sim(r, f, p, m, pol, **kw):
    return simulate_arrays(np.array(r, float), np.array(f), np.array(p, float), m, pol, **kw)[1]["c"]


def test_fifo():
    assert list(sim([0, 1, 2], [0, 0, 0], [3, 1, 1], 1, "FIFO")) == [3, 4, 5]

def test_fifo_two_cores():
    assert list(sim([0, 0, 0], [0, 0, 0], [4, 4, 1], 2, "FIFO")) == [4, 4, 5]

def test_spt():
    assert list(sim([0, .5, .6], [0, 0, 0], [2, 3, 1], 1, "SPT")) == [2, 6, 3]

def test_srpt_preempts():
    assert list(sim([0, 1], [0, 0], [10, 2], 1, "SRPT")) == [12, 3]

def test_sept_hand():
    # A(f0,1) B(f1,9) C(f0,5) D(f2,1) E(f1,1); at t=10: f0=1, f1=9, global=5 -> C(1), D(fallback 5), E(9)
    c = sim([0, .1, 2, 3, 4], [0, 1, 0, 2, 1], [1, 9, 5, 1, 1], 1, "SEPT")
    assert list(c) == [1, 10, 15, 16, 17]

def test_sept_ties_empty_estimators():
    # t=0, empty estimators: every position is 0, ties broken by r then index
    c = sim([0, 0, 0, .1, .1], [0, 1, 0, 1, 0], [2, 5, 2, 5, 2], 1, "SEPT")
    assert list(c) == [2, 7, 9, 16, 11]

def test_serpt_fallback_global():
    # job1 (f1) has no history: ERPT = global mean of (pt - e) over pt >= e; with e beyond every pt it is 0 and the job keeps running
    c = sim([0, 1, 1.5, 3, 4, 4.5], [0, 1, 0, 0, 0, 0], [2, 50, 3, 1, 1, 1], 1, "SERPT")
    assert list(c) == [2, 52, 55, 56, 57, 58]

def test_serpt_preempts_on_arrival():
    # f0 history {2}; job1 (f0, p=10) starts (ERPT 2); at t=3 job2 (f0) arrives (ERPT 2, tie -> lower r wins: job1 stays with e=1 -> 2-1=1)
    c = sim([0, 2, 3], [0, 0, 0], [2, 10, 1], 1, "SERPT")
    # job1 with e=1: pt >= 1 -> {2}: 1; job2: 2 -> job1 continues and completes at 12; then job2
    assert list(c) == [2, 12, 13]

def test_rr_basic():
    assert list(sim([0, 0, 0], [0, 0, 0], [25, 5, 10], 1, "RR", quantum=10)) == [40, 15, 25]

def test_rr_lazy_boundary():
    assert list(sim([0, 15], [0, 0], [100, 5], 1, "RR", quantum=10)) == [105, 25]

def test_rr_two_cores_vs_reference():
    from faasburst import ref_engine
    r = [0, 0, 1]
    p = [30, 30, 5]
    c = sim(r, [0, 0, 0], p, 2, "RR", quantum=10)
    assert np.array_equal(c, ref_engine.rr(r, p, 2, 10.0))
    # by hand: at t=10 queue=[job2]; job0 and job1 expire (order r, index): job0 is queued and job2 starts (10-15); job1 expired with a non-empty queue -> queued, job0 starts (at 10)
    assert c[2] == 15

def test_zero_length_jobs():
    c = sim([0, 0, 1], [0, 0, 0], [0, 3, 0], 1, "FIFO")
    assert list(c) == [0, 3, 3]

def test_roundtrip_io(tmp_path):
    r = np.sort(np.random.default_rng(1).uniform(0, 100, 50))
    f = np.arange(50) % 7
    p = np.random.default_rng(2).uniform(0, 5, 50)
    ip = tmp_path / "x.bin"
    write_input(ip, r, f, p, 3)
    r2, f2, p2, m2 = read_input(ip)
    assert (r2 == r).all() and (f2 == f).all() and (p2 == p).all() and m2 == 3
    s, out = run_engine(ip, "FIFO", out_inv=str(tmp_path / "o.bin"))
    assert (out["r"] == r).all() and (out["p"] == p).all()
    assert np.allclose(out["F"], out["c"] - out["r"])
    assert np.allclose(out["S"], out["F"] / np.maximum(out["p"], 1.0))
    assert abs(s["AF"] - out["F"].mean()) < 1e-9 and s["F99"] == pct99(out["F"]) and s["S99"] == pct99(out["S"])
    assert abs(s["sumP"] - p.sum()) < 1e-9 and s["n"] == 50


def _rand_instance(rng, n, grid):
    r = np.sort(rng.integers(0, max(2, n // 2), n)).astype(float)
    f = rng.integers(0, rng.integers(1, 7), n).astype(np.int32)
    if grid == "int":
        p = rng.choice([0, 1, 2, 3, 5, 8, 13], n).astype(float)
    else:  # 2^-10 grid as in durations.py
        p = np.round(rng.exponential(4, n) * 1024) / 1024
    return r, f, p


@pytest.mark.parametrize("pol", ["FIFO", "SEPT", "SPT", "SRPT", "SERPT"])
@pytest.mark.parametrize("grid", ["int", "q10"])
def test_fast_equals_brute(pol, grid):
    rng = np.random.default_rng(abs(sum(map(ord, pol + grid))) * 7919)
    nt = 0
    for t in range(60):
        n = int(rng.integers(5, 120))
        m = int(rng.integers(1, 5))
        w = int(rng.choice([1, 2, 3, 1000]))
        r, f, p = _rand_instance(rng, n, grid)
        with tempfile.TemporaryDirectory() as td:
            ip = os.path.join(td, "i.bin")
            write_input(ip, r, f, p, m)
            res = []
            for brute in (False, True):
                o = os.path.join(td, f"o{brute}.bin")
                run_engine(ip, pol, window=w, out_inv=o, brute=brute)
                res.append(read_output(o)["c"])
        assert np.array_equal(res[0], res[1]), (pol, grid, t, n, m, w)
        nt += 1
    assert nt == 60


def test_serpt_window_changes_result_somewhere():
    # sanity: the window matters (window=1 and 1000 differ on some instances)
    rng = np.random.default_rng(5)
    diff = 0
    for t in range(40):
        r, f, p = _rand_instance(rng, 80, "int")
        with tempfile.TemporaryDirectory() as td:
            ip = os.path.join(td, "i.bin")
            write_input(ip, r, f, p, 1)
            cs = []
            for w in (1, 1000):
                o = os.path.join(td, f"o{w}.bin")
                run_engine(ip, "SERPT", window=w, out_inv=o)
                cs.append(read_output(o)["c"])
        diff += not np.array_equal(cs[0], cs[1])
    assert diff > 0


def test_regression_simultaneous_completions_update_order():
    """Regression: simultaneous completions must update the estimators in job-index order (otherwise the content of the
    SERPT-LIM FIFO window depends on the internal order of the cores). Instance found by the fuzz test (fast != brute before the fix)."""
    r = [0, 0, 0, 1, 1, 2, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 8, 8]
    f = [1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0]
    p = [3, 8, 1, 2, 3, 5, 2, 0, 5, 3, 2, 1, 2, 13, 5, 13, 1, 13, 0]
    with tempfile.TemporaryDirectory() as td:
        ip = os.path.join(td, "i.bin")
        write_input(ip, r, f, p, 4)
        res = []
        for br in (False, True):
            o = os.path.join(td, f"o{br}")
            run_engine(ip, "SERPT", window=3, out_inv=o, brute=br)
            res.append(read_output(o)["c"])
    assert np.array_equal(res[0], res[1])
    assert list(res[0]) == [3, 8, 1, 3, 4, 8, 15, 8, 8, 17, 6, 9, 8, 22, 14, 22, 18, 21, 8]
