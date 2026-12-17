"""Generators and helpers for validating the engine against queueing theory."""
import math, os, tempfile, json, time
import numpy as np
from scipy import stats
from faasburst.io import write_input, run_engine, read_output

LOGDIR = os.path.join(os.path.dirname(__file__), "..", "out", "logs")


def erlang_c_T(lam, mu, c):
    a = lam / mu
    rho = a / c
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / (math.factorial(c) * (1 - rho))
    pw = top / (s + top)
    return pw / (c * mu - lam) + 1 / mu


def h2_params(es, cv2):
    p1 = 0.5 * (1 + math.sqrt((cv2 - 1) / (cv2 + 1)))
    return p1, 2 * p1 / es, 2 * (1 - p1) / es


def gen_arrivals(n, lam, rng):
    return np.cumsum(rng.exponential(1 / lam, n))


def gen_exp(n, mu, rng):
    return rng.exponential(1 / mu, n)


def gen_h2(n, es, cv2, rng):
    p1, m1, m2 = h2_params(es, cv2)
    pick = rng.random(n) < p1
    return np.where(pick, rng.exponential(1 / m1, n), rng.exponential(1 / m2, n))


def run_rep(kind, seed, n, policy="FIFO", m=1, quantum=10, warm=10_000):
    """Mean flow time after warm-up for one replica."""
    rng = np.random.default_rng(seed)
    if kind == "mmc":
        lam, mu, m = 0.7 * 4, 1.0, 4
        r = gen_arrivals(n, lam, rng)
        p = gen_exp(n, mu, rng)
    elif kind == "mg1":
        lam = 0.7
        r = gen_arrivals(n, lam, rng)
        p = gen_h2(n, 1.0, 4.0, rng)
    else:
        raise ValueError(kind)
    with tempfile.TemporaryDirectory() as td:
        ip = os.path.join(td, "i.bin")
        op = os.path.join(td, "o.bin")
        write_input(ip, r, np.zeros(n, np.int32), p, m)
        run_engine(ip, policy, quantum=quantum, out_inv=op)
        o = read_output(op)
    return float(np.mean(o["F"][warm:]))


def ci95(vals):
    v = np.asarray(vals)
    k = len(v)
    h = stats.t.ppf(0.975, k - 1) * v.std(ddof=1) / math.sqrt(k)
    return v.mean(), h


def log_event(name, d):
    d = {**d, "note": "fixed seeds: re-running with the same seeds checks reproducibility, it is not an independent rerun"}
    os.makedirs(LOGDIR, exist_ok=True)
    with open(os.path.join(LOGDIR, "v1_log.jsonl"), "a") as fh:
        fh.write(json.dumps({"test": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **d}) + "\n")
