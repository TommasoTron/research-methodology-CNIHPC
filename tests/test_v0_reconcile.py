"""Python/C++ reconciliation (catches translation errors only): FIFO and RR-10 on 1000 jobs, C++ == Python reference."""
import numpy as np, pytest
from faasburst.io import simulate_arrays
from faasburst import ref_engine


def inst(seed, integer):
    rng = np.random.default_rng(seed)
    n = 1000
    r = np.sort(rng.integers(0, 60000, n)).astype(float) if integer else np.sort(rng.uniform(0, 60000, n))
    p = rng.choice([1, 3, 7, 10, 20, 50, 100, 400, 2000], n).astype(float) if integer else rng.lognormal(3.5, 1.3, n)
    return r, rng.integers(0, 30, n).astype(np.int32), p


@pytest.mark.parametrize("m", [1, 4, 20])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fifo_exact(m, seed):
    r, f, p = inst(seed, False)
    c = simulate_arrays(r, f, p, m, "FIFO")[1]["c"]
    assert np.array_equal(c, ref_engine.fifo(r, p, m))


@pytest.mark.parametrize("m", [1, 4, 20])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rr10_exact_integers(m, seed):
    r, f, p = inst(seed, True)
    c = simulate_arrays(r, f, p, m, "RR", quantum=10)[1]["c"]
    assert np.array_equal(c, ref_engine.rr(r, p, m, 10.0))


@pytest.mark.parametrize("m", [1, 4, 20])
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_rr10_float_close(m, seed):
    r, f, p = inst(seed, False)
    c = simulate_arrays(r, f, p, m, "RR", quantum=10)[1]["c"]
    ref = ref_engine.rr(r, p, m, 10.0)
    # the C++ engine is lazy (boundaries at start + k q) while the eager reference accumulates: differences ~1e-9
    assert np.max(np.abs(c - ref)) < 1e-6
