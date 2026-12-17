"""Check that the Python engine port (faasburst/py_engine.py) matches the C++ engine (faassim):
per-invocation completion
times for the 6 policies, on small and medium instances with many ties (simultaneous arrivals and
completions, as in
tests/fuzz_fast_vs_brute.py).
Usage: nice -n 19 python scripts/py_engine_check.py [n_instances=300]  ->
out/energy/py_engine_check.json (single process)
"""

import sys, os, json, tempfile
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from faasburst.io import write_input, run_engine, read_output
from faasburst import py_engine

POLS = ["FIFO", "SEPT", "SPT", "RR", "SERPT", "SRPT"]


def rand_instance(rng, n, grid):
    r = np.sort(rng.integers(0, max(2, n // 2), n)).astype(float)
    f = rng.integers(0, rng.integers(1, 7), n).astype(np.int32)
    if grid == "int":
        p = rng.choice([0, 1, 2, 3, 5, 8, 13], n).astype(float)
    else:
        p = np.round(rng.exponential(4, n) * 1024) / 1024
    return r, f, p


def compare(r, f, p, m, pol, td, q=10.0, w=1000):
    ip = os.path.join(td, "i.bin")
    write_input(ip, r, f, p, m)
    op = os.path.join(td, "o.bin")
    s, o = run_engine(ip, pol, quantum=q, window=w, out_inv=op, cores=m)
    cc = o["c"]
    c, ev, mw = py_engine.simulate(r, f, p, m, pol, quantum=q, window=w)
    c = np.array(c)
    rel = float(np.max(np.abs(c - cc) / np.maximum(np.abs(cc), 1.0))) if len(c) else 0.0
    sm = py_engine.summary(r, f, p, c)
    rm = max(
        abs(sm[k] - s[k]) / max(abs(s[k]), 1e-12)
        for k in ("AF", "AS", "F99", "S99", "FF", "FS", "medS", "AF_top", "F99_top")
    )
    return rel, rm, ev == int(s["events"]) and mw == int(s["max_waiting"])


def main(nt=300, seed=2024):
    rng = np.random.default_rng(seed)
    tot, worst, worst_sum, bad, evbad = {}, {}, {}, {}, {}
    for t in range(nt):
        pol = POLS[t % 6]
        grid = ["int", "q10"][(t // 6) % 2]
        n = int(rng.integers(20, 400)) if t % 5 else int(rng.integers(400, 3000))
        m = int(rng.integers(1, 8))
        w = int(rng.choice([1, 2, 3, 5, 1000]))
        q = float(rng.choice([1, 2, 3, 10]))
        r, f, p = rand_instance(rng, n, "int" if pol == "RR" else grid)
        with tempfile.TemporaryDirectory() as td:
            rel, rm, evok = compare(r, f, p, m, pol, td, q, w)
        tot[pol] = tot.get(pol, 0) + 1
        worst[pol] = max(worst.get(pol, 0), rel)
        worst_sum[pol] = max(worst_sum.get(pol, 0), rm)
        bad[pol] = bad.get(pol, 0) + (rel > 1e-9)
        evbad[pol] = evbad.get(pol, 0) + (not evok)
    out = dict(
        instances=nt,
        per_policy=tot,
        mismatches_c=bad,
        max_rel_err_c=worst,
        max_rel_err_summary=worst_sum,
        events_or_maxwait_mismatch=evbad,
    )
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.join(ROOT, "out", "energy"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "out", "energy", "py_engine_check.json"), "w"), indent=1)
    return sum(bad.values())


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 300) else 0)
