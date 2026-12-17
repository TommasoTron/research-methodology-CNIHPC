"""Extended fuzz test (not run by pytest).

The fast engine must equal the brute-force engine (literal Alg. 1) bit for bit on random instances with many
ties, for SEPT/SERPT/SRPT/SPT/FIFO; C++ RR-q must equal the eager Python reference (ref_engine.rr) on integer times.
Note: the SEPT brute force shares the SEPT estimator (TPT/NOC) with the fast engine, so for SEPT this checks
queues, grouping and fallback, not the mean itself; for SERPT the brute-force estimator is independent
(linear scan vs Fenwick tree).
Usage: nice -n 19 python tests/fuzz_fast_vs_brute.py [n_instances=1500]  -> out/logs/fuzz.json (sequential)
"""
import sys, os, json, tempfile
import numpy as np
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
from faasburst.io import write_input, run_engine, read_output
from faasburst import ref_engine
from test_units_engine import _rand_instance
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
rng = np.random.default_rng(99)
tot = {}
bad = {}
for t in range(NT):
    pol = ["SEPT", "SERPT", "SRPT", "SPT", "FIFO", "RR"][t % 6]
    grid = ["int", "q10"][(t // 6) % 2]
    n = int(rng.integers(20, 400))
    m = int(rng.integers(1, 8))
    w = int(rng.choice([1, 2, 3, 5, 1000]))
    r, f, p = _rand_instance(rng, n, "int" if pol == "RR" else grid)
    with tempfile.TemporaryDirectory() as td:
        ip = os.path.join(td, "i.bin")
        write_input(ip, r, f, p, m)
        if pol == "RR":
            q = float(rng.choice([1, 2, 3, 10]))
            o = os.path.join(td, "o")
            run_engine(ip, "RR", quantum=q, out_inv=o)
            a, b = read_output(o)["c"], ref_engine.rr(r, p, m, q)
        else:
            res = []
            for br in (False, True):
                o = os.path.join(td, f"o{br}")
                run_engine(ip, pol, window=w, out_inv=o, brute=br)
                res.append(read_output(o)["c"])
            a, b = res
    key = f"{pol}/{grid if pol != 'RR' else 'int'}"
    tot[key] = tot.get(key, 0) + 1
    bad[key] = bad.get(key, 0) + (not np.array_equal(a, b))
out = dict(instances=NT, total=tot, mismatches=bad, note="SEPT: estimator shared with the brute-force engine")
print(out)
os.makedirs(os.path.join(ROOT, "out", "logs"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "out", "logs", "fuzz.json"), "w"), indent=1)
