"""CPU benchmark of the Python engine (faasburst/py_engine.py) against the C++ engine (faassim) on
Tier 0 instances
(chi=0.9, m=20), conditions A0 and A3 (alpha*), 6 policies.
C++ time = cpu_s column of faassim (std::clock) and the total child-process time (rusage: input
read, simulation, metrics),
median of 3 repetitions. Python time = time.process_time() around py_engine.simulate (I/O and
metrics excluded), stopped after
900 s of CPU (ITIMER_PROF) and recorded as timed_out with the limit as time (a lower bound).
Usage: OMP_NUM_THREADS=1 nice -n 19 python scripts/energy_bench.py [--workers 4] [--instances 1 7 14]
Writes out/energy/py_vs_cpp.csv and out/energy/py_vs_cpp.json.
"""

import argparse, json, os, resource, signal, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from faasburst import arrivals as A, instance as I, py_engine
from faasburst.io import write_input, run_engine

POL6 = [
    ("FIFO", {}),
    ("SEPT", {}),
    ("SPT", {}),
    ("RR", {"quantum": 10}),
    ("SERPT", {"window": 1000}),
    ("SRPT", {}),
]
LIMIT = 900
CPP_REPS = 3


class Timeout(Exception):
    pass


def _alarm(sig, frm):
    raise Timeout()


def task(t):
    inst, cond = t
    freeze = json.load(open(os.path.join(ROOT, "DESIGN_FREEZE.json")))
    alpha = freeze["alpha_star"] if cond == "A3" else None
    ch = I.build_chain(inst, m=20)
    d = I.instance_data(ch, 0.9)
    g = A.generate(d, cond, 1, alpha=alpha)
    uf, f = np.unique(g["f"], return_inverse=True)
    r, p, m = g["r"], g["p"], d["m"]
    rows = []
    signal.signal(signal.SIGPROF, _alarm)
    with tempfile.TemporaryDirectory() as td:
        ip = os.path.join(td, "in.bin")
        write_input(ip, r, f.astype(np.int32), p, m)
        for pol, kw in POL6:
            base = dict(
                instance=inst, cond=cond, policy=pol if pol != "RR" else "RR-10", n=len(r), m=m
            )
            cpp_af = None
            for rep in range(CPP_REPS):
                ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
                s, _ = run_engine(ip, pol, **kw)
                ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
                tot = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
                cpp_af = s["AF"]
                rows.append(
                    {
                        **base,
                        "impl": "cpp",
                        "rep": rep,
                        "cpu_sim_s": s["cpu_s"],
                        "cpu_proc_s": tot,
                        "timed_out": False,
                        "AF": s["AF"],
                    }
                )
            rl = list(map(float, r))
            fl = f.tolist()
            pl = list(map(float, p))  # conversion kept outside the timed region
            t0 = time.process_time()
            to = False
            c = None
            signal.setitimer(signal.ITIMER_PROF, LIMIT)
            try:
                c, ev, mw = py_engine.simulate(rl, fl, pl, m, pol, **kw)
            except Timeout:
                to = True
            signal.setitimer(signal.ITIMER_PROF, 0)
            dt = time.process_time() - t0
            af = float(np.mean(np.array(c) - r)) if c is not None else None
            rows.append(
                {
                    **base,
                    "impl": "py",
                    "rep": 0,
                    "cpu_sim_s": dt,
                    "cpu_proc_s": None,
                    "timed_out": to,
                    "AF": af,
                    "AF_rel_diff_vs_cpp": (
                        abs(af - cpp_af) / abs(cpp_af) if af is not None else None
                    ),
                }
            )
            cpp_med = np.median(
                [
                    x["cpu_sim_s"]
                    for x in rows
                    if x["impl"] == "cpp" and x["policy"] == base["policy"]
                ]
            )
            timeout_tag = " TIMEOUT" if to else ""
            print(
                f"{inst} {cond} {base['policy']}: py {dt:.1f}s{timeout_tag} cpp {cpp_med:.3f}s",
                flush=True,
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--instances", type=int, nargs="+", default=[1, 7, 14])
    a = ap.parse_args()
    assert a.workers <= 4
    tasks = [(i, c) for i in a.instances for c in ("A0", "A3")]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for rr in ex.map(task, tasks):
            rows += rr
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "out", "energy"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "out", "energy", "py_vs_cpp.csv"), index=False)
    cpp = (
        df[df.impl == "cpp"]
        .groupby(["instance", "cond", "policy"])[["cpu_sim_s", "cpu_proc_s"]]
        .median()
        .rename(columns=lambda c: c + "_cpp")
    )
    py = (
        df[df.impl == "py"]
        .set_index(["instance", "cond", "policy"])[["cpu_sim_s", "timed_out"]]
        .rename(columns={"cpu_sim_s": "cpu_sim_s_py"})
    )
    j = cpp.join(py).reset_index()
    j["ratio_sim"] = j.cpu_sim_s_py / j.cpu_sim_s_cpp
    j["ratio_proc"] = j.cpu_sim_s_py / j.cpu_proc_s_cpp
    out = dict(
        config=dict(
            instances=a.instances,
            conds=["A0", "A3(alpha_star)"],
            chi=0.9,
            m=20,
            cpp_reps=CPP_REPS,
            py_limit_cpu_s=LIMIT,
        ),
        per_policy={},
        n_timed_out=int(j.timed_out.sum()),
        max_rel_AF_diff_py_vs_cpp=float(df.AF_rel_diff_vs_cpp.max()),
    )
    for pol, g in j.groupby("policy", sort=False):
        out["per_policy"][pol] = dict(
            ratio_sim_median=float(g.ratio_sim.median()),
            ratio_sim_min=float(g.ratio_sim.min()),
            ratio_sim_max=float(g.ratio_sim.max()),
            ratio_proc_median=float(g.ratio_proc.median()),
            py_cpu_s_median=float(g.cpu_sim_s_py.median()),
            cpp_cpu_s_median=float(g.cpu_sim_s_cpp.median()),
            n=len(g),
            n_timed_out=int(g.timed_out.sum()),
        )
    # overall, equal weight on the 6 policies: ratio of total times (Python CPU / C++ CPU) and mean
    # of the ratios
    out["overall_equal_mix"] = dict(
        ratio_of_sums_sim=float(j.cpu_sim_s_py.sum() / j.cpu_sim_s_cpp.sum()),
        ratio_of_sums_proc=float(j.cpu_sim_s_py.sum() / j.cpu_proc_s_cpp.sum()),
        mean_of_policy_median_ratios=float(
            np.mean([v["ratio_sim_median"] for v in out["per_policy"].values()])
        ),
        geomean_ratio_sim=float(np.exp(np.log(j.ratio_sim).mean())),
        note="se timed_out>0 i tempi Python sono limiti inferiori",
    )
    json.dump(out, open(os.path.join(ROOT, "out", "energy", "py_vs_cpp.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
