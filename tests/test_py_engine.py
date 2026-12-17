"""The Python port (faasburst/py_engine.py) matches faassim completion times for the 6 policies (few instances; the extended check is scripts/py_engine_check.py)."""
import os, sys, tempfile
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from py_engine_check import rand_instance, compare


@pytest.mark.parametrize("pol", ["FIFO", "SEPT", "SPT", "RR", "SERPT", "SRPT"])
def test_py_engine_equals_cpp(pol):
    rng = np.random.default_rng(abs(sum(map(ord, pol))) * 31)
    for t in range(8):
        n = int(rng.integers(10, 150))
        m = int(rng.integers(1, 6))
        grid = "int" if (pol == "RR" or t % 2) else "q10"
        r, f, p = rand_instance(rng, n, grid)
        with tempfile.TemporaryDirectory() as td:
            rel, rm, evok = compare(r, f, p, m, pol, td, q=float(rng.choice([1, 2, 10])), w=int(rng.choice([1, 3, 1000])))
        assert rel <= 1e-9 and rm <= 1e-9 and evok, (pol, t, rel, rm)
