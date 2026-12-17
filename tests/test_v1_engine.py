"""Engine validation against queueing theory: 10^6 jobs x 10 replicas, warm-up 10^4, theoretical value inside the 95% CI (t, 9 dof).

A failing check is rerun once with new seeds; a second failure is an error. Every attempt is logged to out/logs/v1_log.jsonl.
"""
import math, os, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pytest
from faasburst.io import simulate_arrays, run_engine, write_input, read_output, pct99
from v1_common import *

N = int(os.environ.get("V1_N", 1_000_000))
REPS = 10
Q_PS = 0.002  # RR quantum as a fraction of E[S] = 1 (residual bias is O(q))


def replicas(kind, seeds, **kw):
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(lambda s: run_rep(kind, s, N, **kw), seeds))


def check(name, kind, target, **kw):
    for attempt, base in enumerate([1000, 5000]):
        v = replicas(kind, range(base, base + REPS), **kw)
        mean, h = ci95(v)
        ok = abs(mean - target) <= h
        log_event(name, dict(attempt=attempt + 1, seeds=f"{base}..{base + REPS - 1}", mean=mean, half_width=h, target=target, ok=bool(ok), n_jobs=N, rel_err=(mean - target) / target))
        if ok:
            return
    pytest.fail(f"{name}: theoretical value {target} outside the CI {mean} +- {h} even after rerun")


def test_mmc_erlang_c():
    check("mmc_erlangC_c4_rho0.7", "mmc", erlang_c_T(2.8, 1.0, 4))


def test_mg1_pollaczek_khinchine_h2():
    # E[T] = E[S] + lam E[S^2] / (2 (1-rho)), E[S^2] = (1+CV^2) E[S]^2
    lam, es, cv2 = 0.7, 1.0, 4.0
    rho = lam * es
    check("mg1_PK_H2_cv4_rho0.7", "mg1", es + lam * (1 + cv2) * es ** 2 / (2 * (1 - rho)))


def test_rr_small_quantum_matches_processor_sharing_on_h2():
    # RR with small q approaches PS: E[T] = E[S]/(1-rho), insensitive to the distribution; FIFO would give 6.83.
    check("rr_PS_mg1_H2_cv4_rho0.7_q%g" % Q_PS, "mg1", 1.0 / 0.3, policy="RR", quantum=Q_PS)


def test_rr_is_not_fifo_discriminates():
    v = replicas("mg1", range(77, 82), policy="RR", quantum=0.05)
    assert abs(np.mean(v) - 6.8333) > 2.0  # RR is far from the FIFO P-K value, so the RR/PS test has power


def work_integral(r, c, m):
    t = np.concatenate([r, c])
    d = np.concatenate([np.ones(len(r)), -np.ones(len(c))])
    o = np.argsort(t, kind="stable")
    t = t[o]
    d = d[o]
    N = np.cumsum(d)
    return float(np.sum(np.minimum(m, N[:-1]) * np.diff(t)))


def heavy_instance(seed, n=4000, m=3):
    rng = np.random.default_rng(seed)
    r = np.sort(rng.uniform(0, 3000, n))
    f = rng.integers(0, 40, n).astype(np.int32)
    p = np.round(rng.lognormal(0.3, 1.4, n) * 1024) / 1024
    return r, f, p, m


@pytest.mark.parametrize("pol", ["FIFO", "SEPT", "SPT", "RR", "SERPT", "SRPT"])
@pytest.mark.parametrize("m", [1, 3, 8])
def test_work_conservation_and_total_work(pol, m):
    r, f, p, _ = heavy_instance(3, m=m)
    s, o = simulate_arrays(r, f, p, m, pol, quantum=10 if pol != "RR" else 5)
    assert abs(s["sumP"] - p.sum()) < 1e-6
    assert np.all(o["c"] >= r + p - 1e-9)
    w = work_integral(r, o["c"], m)
    assert abs(w - p.sum()) / p.sum() < 1e-9, (w, p.sum())  # busy cores == min(m, N(t)) <=> work conserving


def test_makespan_equal_across_policies_one_core():
    r, f, p, _ = heavy_instance(4, m=1)
    ms = {}
    for pol in ["FIFO", "SEPT", "SPT", "RR", "SERPT", "SRPT"]:
        ms[pol] = simulate_arrays(r, f, p, 1, pol, quantum=5)[0]["makespan"]
    assert max(ms.values()) - min(ms.values()) < 1e-6, ms


@pytest.mark.parametrize("seed", range(8))
def test_srpt_not_worse_than_others_one_core(seed):
    r, f, p, _ = heavy_instance(seed, n=2000, m=1)
    af = {}
    for pol in ["FIFO", "SEPT", "SPT", "RR", "SERPT", "SRPT"]:
        af[pol] = simulate_arrays(r, f, p, 1, pol, want_inv=False, quantum=5)[0]["AF"]
    assert all(af["SRPT"] <= v + 1e-9 for v in af.values()), af
