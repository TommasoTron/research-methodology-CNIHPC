"""Estimate how often a CORRECT engine fails a "10^5 jobs, 5% relative tolerance" check (warm-up 10^4).

This motivates the 95% CI criterion on 10^6 jobs x 10 replicas used in test_v1_engine.py.
Usage: python tests/v1_criterion_power.py [replicas]   -> prints and saves out/logs/v1_criterion_power.json
"""
import sys, os, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from v1_common import *

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
cases = [("M/M/4 rho=0.7 vs Erlang C", "mmc", erlang_c_T(2.8, 1, 4), {}),
         ("M/H2/1 CV2=4 rho=0.7 vs Pollaczek-Khinchine (FIFO)", "mg1", 1 + 0.7 * 5 / 0.6, {}),
         ("M/H2/1 RR q=0.002 vs PS", "mg1", 1 / 0.3, dict(policy="RR", quantum=0.002))]
res = {}
for name, kind, tgt, kw in cases:
    with ThreadPoolExecutor(4) as ex:
        v = np.array(list(ex.map(lambda s: run_rep(kind, 900000 + s, 100_000, **kw), range(REPS))))
    frac = float(np.mean(np.abs(v - tgt) / tgt > 0.05))
    res[name] = dict(reps=REPS, fail_fraction_5pct=frac, rel_sd=float(v.std() / tgt), mean_rel_bias=float(v.mean() / tgt - 1))
    print(name, res[name], flush=True)
os.makedirs(LOGDIR, exist_ok=True)
json.dump(res, open(os.path.join(LOGDIR, "v1_criterion_power.json"), "w"), indent=1)
