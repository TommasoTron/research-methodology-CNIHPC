"""Generate inputs, run faassim in parallel and collect summary.csv.

Usage: python -m faasburst.run --v2 [--n 20] | --pilot | --tier0 | --tier0-rep | --tier1 | --tier2 | --tier3 |
       --tier3b | --tier1c --freeze DESIGN_FREEZE.json | --task-file F --task-index I
Option --slurm OUT.sh writes (without submitting) a Slurm job-array script that runs the tasks via --task-file.
A task = one input (instance, chi, condition, replica seed) + a list of policies. Output: out/<name>/summary.csv.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from . import ROOT, arrivals as A, instance as I, durations as D
from .io import write_input, run_engine, read_output

POL6 = [("FIFO", {}), ("SEPT", {}), ("SPT", {}), ("RR", {"quantum": 10}), ("SERPT", {"window": 1000}), ("SRPT", {})]
POL4 = [("FIFO", {}), ("SEPT", {}), ("RR", {"quantum": 10}), ("SERPT", {"window": 1000})]
_CH = {}


def _chain(seed, m, grid=None):
    # the env-var variants are part of the key so that cached chains are never mixed
    key = (seed, m, tuple(grid) if grid else None, os.environ.get("FAASBURST_PCT6") != "0",
           os.environ.get("FAASBURST_SELECT") != "rescan")
    if key not in _CH:
        if len(_CH) > 4:
            _CH.clear()
        _CH[key] = I.build_chain(seed, m=m, **({"grid": list(grid)} if grid else {}))
    return _CH[key]


def run_task(t):
    """t: dict(tier, instance, chi, cond, alpha, c2star, seed, policies=[(name, kw)], m, label)."""
    rows = []
    ch = _chain(t["instance"], t.get("m", 20), t.get("grid"))
    chi = t["chi"]
    d = I.instance_data(ch, chi)
    if t.get("scale_to") is not None:
        # exploratory fixed-mix runs: same functions as the chi instance, load scaled down to scale_to
        d = I.scale_load(d, t["scale_to"])
    g = A.generate(d, t["cond"], t["seed"], alpha=t.get("alpha"), c2star=t.get("c2star"))
    T = d["counts"].shape[1]
    st = A.arrival_stats(g["r"], g["f"], g["p"], T)
    uf, f = np.unique(g["f"], return_inverse=True)  # compact the function ids
    with tempfile.TemporaryDirectory() as td:
        ip = os.path.join(td, "in.bin")
        write_input(ip, g["r"], f.astype(np.int32), g["p"], d["m"])
        for pol, kw in t["policies"]:
            t0 = time.time()
            op = os.path.join(td, "o.bin")
            if pol == "SEPTM":  # analytic mean per (compacted) function; exploratory policy only
                kw = {**kw, "fmean": D.analytic_mean(d["pct"][uf])}
            s, _ = run_engine(ip, pol, out_inv=op, **kw)
            o = read_output(op)
            row = dict(tier=t["tier"], instance=t["instance"], chi=chi, chi_real=d["chi_real"],
                       exhausted=bool(d["exhausted"]), day=d["day"], t1=d["t1"], condition=t["label"],
                       alpha=t.get("alpha"), c2star=t.get("c2star"), seed=t["seed"],
                       policy=pol if pol != "RR" else f"RR-{int(kw['quantum'])}",
                       wall_s=time.time() - t0, AS_pmin10=float(np.mean(o["F"] / np.maximum(o["p"], 10.0))))
            if pol == "SEPTM":  # share of invocations of functions with <= 2 invocations in the instance (SEPTM rows only)
                row["share_jobs_f_le2"] = float((np.bincount(f)[f] <= 2).mean())
            # optional columns: only present for the runs that use them, so other tiers keep their schema
            if t.get("chi_target") is not None:
                row["chi_target"] = t["chi_target"]
            if t.get("scale_to") is not None:
                row["scale_to"] = t["scale_to"]
            row.update({k: v for k, v in s.items() if k not in ("policy",)})
            row.update({"arr_" + k: v for k, v in st.items()})
            row.update({"gen_" + k: v for k, v in g["meta"].items()})
            rows.append(row)
    return rows


def run_tasks(tasks, outdir, workers=14, log=None):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(run_task, tasks)):
            rows += r
            if log:
                print(f"[{k + 1}/{len(tasks)}] {time.time() - t0:.0f}s", file=log, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "summary.csv"), index=False)
    return df


# ---------------- experiment configurations ----------------
def v2_tasks(n=20, with_a0=False, policies=POL6):
    ts = [dict(tier="V2", instance=i, chi=0.9, cond="A0p", label="A0p", seed=i, policies=policies)
          for i in range(1, n + 1)]
    if with_a0:
        ts += [dict(tier="V2", instance=i, chi=0.9, cond="A0", label="A0", seed=i, policies=policies)
               for i in range(1, n + 1)]
    return ts


def freeze_defaults():
    return dict(alpha_mild=16.0, alpha_med=4.0, alpha_star=1.0, alpha_stress=0.25, chi_low=0.08,
                source="provisional fallback")


def tier0_tasks(freeze, instances, seeds=(1, 2), tier="T0", chi_low=None):
    a = freeze
    c2s = A.c2_from_alpha(a["alpha_star"])
    ts = []
    cl = chi_low or a.get("chi_low", 0.08)
    for i in instances:
        for s in seeds:
            base = dict(tier=tier, instance=i, seed=s)
            ts.append({**base, "chi": 0.9, "cond": "A0", "label": "A0", "policies": POL6 + [("RR", {"quantum": 100})]})
            for lab, al in (("A3_mild", a["alpha_mild"]), ("A3_med", a["alpha_med"]),
                            ("A3_star", a["alpha_star"]), ("A3_stress", a["alpha_stress"])):
                pol = POL6 + ([("RR", {"quantum": 100})] if lab == "A3_star" else [])
                ts.append({**base, "chi": 0.9, "cond": "A3", "label": lab, "alpha": al, "policies": pol})
            ts.append({**base, "chi": 0.9, "cond": "A1", "label": "A1_star", "alpha": a["alpha_star"], "policies": POL6})
            ts.append({**base, "chi": 0.9, "cond": "R1", "label": "R1_star", "alpha": A.alpha_r1(c2s), "policies": POL6})
            ts.append({**base, "chi": 0.9, "cond": "R2", "label": "R2_star", "c2star": c2s, "policies": POL6})
            ts.append({**base, "chi": cl, "cond": "A0", "label": "A0_chilow", "policies": POL4})
            ts.append({**base, "chi": cl, "cond": "A3", "label": "A3_star_chilow", "alpha": a["alpha_star"],
                       "policies": POL4})
    return ts


def _a0_a3star(a, chi, m, tier, instances, seeds):
    return [dict(tier=tier, instance=i, seed=s, chi=chi, m=m, cond=c, label=lab, alpha=al, policies=POL6)
            for i in instances for s in seeds
            for c, lab, al in (("A0", "A0", None), ("A3", "A3_star", a["alpha_star"]))]


def tier3_tasks(freeze, instances=range(1, 21), seeds=(1, 2), ms=(10, 50)):
    """Number of cores: m in {10, 50} x {A0, A3(alpha*)} x POL6, chi = 0.9."""
    return [t for m in ms for t in _a0_a3star(freeze, 0.9, m, "T3", instances, seeds)]


def tier3b_tasks(freeze, instances=range(1, 21), seeds=(1, 2), ms=(30, 40)):
    """Exploratory: same design as tier3_tasks with m in {30, 40}, tier label "T3b"."""
    return [t for m in ms for t in _a0_a3star(freeze, 0.9, m, "T3b", instances, seeds)]


def tier2_tasks(freeze, instances=range(1, 21), seeds=(1, 2), chis=(0.7, 1.0)):
    """Load: chi in {0.7, 1.0} x {A0, A3(alpha*)} x POL6, m = 20."""
    # a chi outside GRID (e.g. 0.8, exploratory) rebuilds the chain with that level inserted;
    # for 0.7 and 1.0 nothing changes
    return [{**t, "grid": sorted(set(I.GRID) | {chi})} if chi not in I.GRID else t
            for chi in chis for t in _a0_a3star(freeze, chi, 20, "T2", instances, seeds)]


def tier2mf_tasks(freeze, instances=range(1, 21), seeds=(1, 2), chi=0.9, to=0.7, tier="T2mf"):
    """Exploratory fixed-mix load test: chi = 0.9 instances scaled down to `to` with I.scale_load."""
    return [{**t, "tier": tier, "scale_to": to} for t in _a0_a3star(freeze, chi, 20, tier, instances, seeds)]


LS_LOADS = (0.75, 0.80, 0.85)


def tier2ls_tasks(freeze, instances=range(1, 21), seeds=(1, 2), loads=LS_LOADS):
    """Exploratory load sweep at fixed mix: tier2mf_tasks for each load in `loads` (tier label T2ls)."""
    return [t for to in loads for t in tier2mf_tasks(freeze, instances, seeds, 0.9, to, tier="T2ls")]


def tier1_tasks(freeze, instances=range(1, 21), seeds=(1, 2)):
    """A1 at alpha_mild, alpha_med, alpha_stress from the freeze file, POL6, chi = 0.9.

    A1 at alpha* and A0/A3 at the same alphas are in tier 0.
    """
    a = freeze
    return [dict(tier="T1", instance=i, seed=s, chi=0.9, cond="A1", label=lab, alpha=a[k], policies=POL6)
            for i in instances for s in seeds
            for lab, k in (("A1_mild", "alpha_mild"), ("A1_med", "alpha_med"), ("A1_stress", "alpha_stress"))]


K_MAX_C2 = A.K - 1      # A1 needs alpha > 0, i.e. c2 < K - 1 = 59
ALPHA_MIN_1B = 0.01     # generator limit (the Dirichlet is almost degenerate below this)


def tier1b_alphas(freeze=None, root=None):
    """Per-instance alpha for A1, for instance i and level L in {star, med}, using only existing tier 0/1 data.

    Target: mean over seeds of arr_c2hat_ratio_all of the A3_L runs of instance i (T0). H_cnt and N: mean over
    the existing A1 runs of the instance (T0 + T1). c2_A1 = target / (H_cnt N / (N - 1)); alpha = alpha_from_c2.
    Excluded (alpha None) if c2_A1 >= K - 1 or alpha < ALPHA_MIN_1B.
    """
    root = root or ROOT
    t0 = pd.read_csv(root / "out/tier0/summary.csv")
    t1 = pd.read_csv(root / "out/tier1/summary.csv")
    d = pd.concat([t0[t0.tier == "T0"], t1], ignore_index=True)
    d = d[d.policy == "FIFO"]
    a1 = d[d.condition.str.startswith("A1_")].groupby("instance")[["arr_H_cnt", "arr_N_mean_per_min"]].mean()
    out = {}
    for lv in ("star", "med"):
        tgt = d[d.condition == f"A3_{lv}"].groupby("instance").arr_c2hat_ratio_all.mean()
        for i in sorted(a1.index):
            H, N = a1.loc[i, "arr_H_cnt"], a1.loc[i, "arr_N_mean_per_min"]
            c2 = float(tgt[i] / (H * N / (N - 1)))
            al = float(A.alpha_from_c2(c2)) if c2 < K_MAX_C2 else None
            if al is not None and al < ALPHA_MIN_1B:
                al = None
            out[(i, lv)] = dict(target=float(tgt[i]), H=float(H), N=float(N), c2_A1=c2, alpha=al)
    return out


def tier1b_tasks(freeze=None, instances=range(1, 21), seeds=(1, 2)):
    """A1 with a per-instance alpha (tier1b_alphas), chi = 0.9, m = 20, POL6, tier "T1b"; labels A1b_star / A1b_med."""
    al = tier1b_alphas(freeze)
    return [dict(tier="T1b", instance=i, seed=s, chi=0.9, cond="A1", label=f"A1b_{lv}", alpha=al[(i, lv)]["alpha"],
                 policies=POL6)
            for i in instances for s in seeds for lv in ("star", "med") if al[(i, lv)]["alpha"] is not None]


# ---------------- reverse matching (tier "T1c"; preregistered in out/preregistration/prereg_tier1b_prime.md) ----------------
T1C_INSTANCES = tuple(range(3001, 3041))
T1C_SEEDS = (21, 22)            # seeds 5, 6 were already used by the V2 runs (seeds 1..20)
T1C_RATIO_RANGE = (0.9, 1.1)    # manipulation check: rho_i = c2hat(A3_match) / c2hat(A1*) per instance
T1C_PREREG = "out/preregistration/prereg_tier1b_prime"


def check_prereg(root=None, base=None):
    """Check that the preregistration file matches the hash stored in the .sha256 file.

    Run before the runs on the preregistered instances. base: path without extension (default: tier 1c).
    """
    import hashlib
    root = root or ROOT
    base = base or T1C_PREREG
    md = root / (base + ".md")
    want = (root / (base + ".sha256")).read_text().split()[0]
    got = hashlib.sha256(md.read_bytes()).hexdigest()
    if got != want:
        raise RuntimeError(f"preregistration modified after hashing: {got} != {want}")
    return got


def tier1c_stage1_tasks(freeze, instances=T1C_INSTANCES, seeds=T1C_SEEDS):
    """Stage 1: A0 and A1c_star (alpha = alpha* from the freeze file), chi = 0.9, m = 20, POL6, tier "T1c"."""
    return [dict(tier="T1c", instance=i, seed=s, chi=0.9, cond=c, label=lab, alpha=al, policies=POL6)
            for i in instances for s in seeds
            for c, lab, al in (("A0", "A0", None), ("A1", "A1c_star", freeze["alpha_star"]))]


def tier1c_alphas(df1):
    """Reverse matching from the stage-1 summary df1.

    Per instance: target = mean over seeds of arr_c2hat_ratio_all of the A1c_star runs (FIFO rows are used,
    since all policies share the same input); alpha_A3 = alpha_from_c2(target). Only arrival statistics are
    used, never policy metrics. alpha is None (instance excluded) if the target is not finite, >= K - 1, or
    alpha < ALPHA_MIN_1B. Returns {instance: dict}.
    """
    d = df1[(df1.policy == "FIFO") & (df1.condition == "A1c_star")]
    tgt = d.groupby("instance").arr_c2hat_ratio_all.mean()
    out = {}
    for i, c2 in tgt.items():
        al = float(A.alpha_from_c2(c2)) if np.isfinite(c2) and 0 < c2 < K_MAX_C2 else None
        if al is not None and al < ALPHA_MIN_1B:
            al = None
        out[int(i)] = dict(c2hat_target=float(c2), alpha=al)
    return out


def tier1c_stage2_tasks(alphas, seeds=T1C_SEEDS):
    """Stage 2: A3c_match with a per-instance alpha (tier1c_alphas), same seeds, chi = 0.9, m = 20, POL6, tier "T1c"."""
    return [dict(tier="T1c", instance=i, seed=s, chi=0.9, cond="A3", label="A3c_match", alpha=v["alpha"], policies=POL6)
            for i, v in sorted(alphas.items()) for s in seeds if v["alpha"] is not None]


def tier1c_ratio(df):
    """Manipulation check per instance: mean over seeds of arr_c2hat_ratio_all(A3c_match) / (A1c_star)."""
    b = df[df.policy == "FIFO"]
    c = {k: b[b.condition == k].groupby("instance").arr_c2hat_ratio_all.mean() for k in ("A1c_star", "A3c_match")}
    return (c["A3c_match"] / c["A1c_star"]).dropna()


# ---------------- 100-instance confirmation: new instances and seeds, same design ----------------
C100_PILOT_INSTANCES = tuple(range(4001, 4021))
C100_PILOT_SEEDS = (30,)
C100_INSTANCES = tuple(range(5001, 5101))
C100_SEEDS = (31, 32)
C100_LS_LOADS = (0.80, 0.85)
C100_M50 = (50,)
C100_PARTS = ("main", "ls", "m50")
C100_MAIN_LABELS = ("A0", "A3_mild", "A3_med", "A3_star", "A3_stress")


def confirm100_pilot_tasks(freeze, instances=C100_PILOT_INSTANCES, seeds=C100_PILOT_SEEDS):
    """Pilot of the confirmation: full tier0_tasks design on instances 4001-4020, tier "C100p"."""
    return tier0_tasks(freeze, instances, seeds=seeds, tier="C100p")


def confirm100_main_tasks(freeze, instances=C100_INSTANCES, seeds=C100_SEEDS):
    """Main setting chi = 0.9, m = 20: the A0 and A3 (mild/med/alpha*/stress) conditions of tier 0, tier "C100"."""
    return [t for t in tier0_tasks(freeze, instances, seeds=seeds, tier="C100") if t["label"] in C100_MAIN_LABELS]


def confirm100_ls_tasks(freeze, instances=C100_INSTANCES, seeds=C100_SEEDS, loads=C100_LS_LOADS):
    """chi = 0.80 and 0.85 at fixed mix (as tier2ls_tasks: chi = 0.9 instances scaled with scale_load), tier "C100ls"."""
    return [{**t, "tier": "C100ls"} for t in tier2ls_tasks(freeze, instances, seeds, loads)]


def confirm100_m50_tasks(freeze, instances=C100_INSTANCES, seeds=C100_SEEDS):
    """m = 50, chi = 0.9: same design as tier3_tasks (A0 and A3 alpha*, POL6), tier "C100m50"."""
    return [{**t, "tier": "C100m50"} for t in tier3_tasks(freeze, instances, seeds, ms=C100_M50)]


# remaining load/core-count cells; not part of the default --c100-parts
C100_EXT_PARTS = ("nested07", "nested08", "mf07", "ls075", "ls0825", "chi10", "m10", "m3040")


def confirm100_ext_tasks(freeze, part, instances=C100_INSTANCES, seeds=C100_SEEDS):
    """Remaining cells, same design as the original runs; tier "C100<part>".

    Each task carries `chi_target` (explicit target load: in some parts chi is always 0.9 and the load is scale_to).
    """
    base = dict(
        nested07=lambda: tier2_tasks(freeze, instances, seeds, chis=(0.7,)),
        nested08=lambda: tier2_tasks(freeze, instances, seeds, chis=(0.8,)),
        mf07=lambda: tier2mf_tasks(freeze, instances, seeds, 0.9, 0.7),
        ls075=lambda: tier2ls_tasks(freeze, instances, seeds, (0.75,)),
        ls0825=lambda: tier2ls_tasks(freeze, instances, seeds, (0.825,)),
        chi10=lambda: tier2_tasks(freeze, instances, seeds, chis=(1.0,)),
        m10=lambda: tier3_tasks(freeze, instances, seeds, ms=(10,)),
        m3040=lambda: tier3b_tasks(freeze, instances, seeds, ms=(30, 40)))[part]()
    return [{**t, "tier": "C100" + part,
             "chi_target": t["scale_to"] if t.get("scale_to") is not None else t["chi"]} for t in base]


def confirm100_tasks(freeze, part, instances=C100_INSTANCES, seeds=C100_SEEDS):
    if part in C100_EXT_PARTS:
        return confirm100_ext_tasks(freeze, part, instances, seeds)
    return dict(main=confirm100_main_tasks, ls=confirm100_ls_tasks, m50=confirm100_m50_tasks)[part](freeze, instances, seeds)


def write_slurm(tasks, path, name="faasburst"):
    tf = os.path.splitext(path)[0] + "_tasks.json"
    json.dump(tasks, open(tf, "w"))
    open(path, "w").write(f"""#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --array=0-{len(tasks) - 1}%32
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=out/logs/slurm_%A_%a.log
# Generated by faasburst.run --slurm (not submitted). Submit from the repository root: sbatch {path}
# absolute path fixed at generation time (under sbatch, $0 points to the spooled copy)
cd "{os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))}"
.venv/bin/python -m faasburst.run --task-file {tf} --task-index $SLURM_ARRAY_TASK_ID --outdir out/slurm_rows
""")
    return tf


def _load_freeze(path):
    return json.load(open(path)) if path else json.load(open(ROOT / "DESIGN_FREEZE.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--with-a0", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--tier0", action="store_true")
    ap.add_argument("--tier0-rep", action="store_true",
                    help="confirmatory replica: instances and seeds from confirm_replica in the freeze file")
    ap.add_argument("--freeze")
    ap.add_argument("--tier1b", action="store_true", help="tier 1b (preregistered, exploratory) -> out/tier1b")
    ap.add_argument("--tier1c", action="store_true",
                    help="tier 1c, confirmatory (reverse matching, stages 1+2) -> out/tier1c; instances 3001-3040, seeds 21-22")
    ap.add_argument("--c1-instances", type=int, nargs="+",
                    help="smoke tests only, outside the preregistered range (e.g. 9001); --outdir required")
    ap.add_argument("--c1-seeds", type=int, nargs="+")
    for k in (1, 2, 3):
        ap.add_argument(f"--tier{k}", action="store_true", help=f"tier {k} on instances 1-20, seeds 1-2 -> out/tier{k}")
    ap.add_argument("--tier3b", action="store_true",
                    help="exploratory: tier 3 at m=30,40 (same design as --tier3) -> out/tier3_m3040")
    ap.add_argument("--tier2mf", action="store_true",
                    help="exploratory: tier 2 at fixed mix (chi=0.9 scaled to 0.7) -> out/tier2_mixfixed")
    ap.add_argument("--tier2ls", action="store_true",
                    help="exploratory: load sweep at fixed mix (chi=0.9 scaled to --ls-loads) -> out/tier2_loadsweep")
    ap.add_argument("--ls-loads", default="0.75,0.80,0.85", help="comma-separated loads for --tier2ls")
    ap.add_argument("--tier2nested08", action="store_true",
                    help="exploratory: nested tier 2 at chi=0.8 only -> out/tier2_nested08")
    ap.add_argument("--confirm100-pilot", action="store_true",
                    help="pilot of the 100-instance confirmation (instances 4001-4020, seed 30) -> out/confirm100/pilot")
    ap.add_argument("--confirm100", action="store_true",
                    help="100-instance confirmation (5001-5100, seeds 31-32): parts main, ls, m50 -> out/confirm100/<part>")
    ap.add_argument("--c100-parts", default="main,ls,m50", help="comma-separated parts of --confirm100")
    ap.add_argument("--c100-instances", type=int, nargs="+", help="smoke tests only (--outdir required)")
    ap.add_argument("--c100-seeds", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--outdir")
    ap.add_argument("--slurm")
    ap.add_argument("--task-file")
    ap.add_argument("--task-index", type=int)
    a = ap.parse_args()
    if a.tier1c:
        fr = _load_freeze(a.freeze)
        ins = tuple(a.c1_instances or T1C_INSTANCES)
        sd = tuple(a.c1_seeds or T1C_SEEDS)
        prereg_run = (ins == T1C_INSTANCES and sd == T1C_SEEDS)
        if prereg_run:
            print("prereg OK, sha256", check_prereg(), file=sys.stderr)
        elif not a.outdir or os.path.abspath(a.outdir) == str(ROOT / "out" / "tier1c"):
            ap.error("smoke test: give an --outdir different from out/tier1c")
        outdir = a.outdir or str(ROOT / "out" / "tier1c")
        os.makedirs(outdir, exist_ok=True)
        df1 = run_tasks(tier1c_stage1_tasks(fr, ins, sd), outdir, a.workers, log=sys.stderr)
        df1.to_csv(os.path.join(outdir, "summary_stage1.csv"), index=False)
        al = tier1c_alphas(df1)
        json.dump({str(i): v for i, v in al.items()}, open(os.path.join(outdir, "alphas.json"), "w"), indent=1)
        df2 = run_tasks(tier1c_stage2_tasks(al, sd), outdir, a.workers, log=sys.stderr)
        df = pd.concat([df1, df2], ignore_index=True)
        df.to_csv(os.path.join(outdir, "summary.csv"), index=False)
        print(f"{len(df)} rows -> {outdir}/summary.csv")
        return
    if a.confirm100 or a.confirm100_pilot:
        fr = _load_freeze(a.freeze)
        smoke = bool(a.c100_instances or a.c100_seeds)
        if smoke and not a.outdir:
            ap.error("smoke test: --outdir is required")
        base = a.outdir or str(ROOT / "out" / "confirm100")
        if a.confirm100_pilot:
            df = run_tasks(confirm100_pilot_tasks(fr, tuple(a.c100_instances or C100_PILOT_INSTANCES),
                                                  tuple(a.c100_seeds or C100_PILOT_SEEDS)),
                           os.path.join(base, "pilot"), a.workers, log=sys.stderr)
            print(f"{len(df)} rows -> {base}/pilot/summary.csv")
            return
        for part in a.c100_parts.split(","):
            df = run_tasks(confirm100_tasks(fr, part, tuple(a.c100_instances or C100_INSTANCES),
                                            tuple(a.c100_seeds or C100_SEEDS)),
                           os.path.join(base, part), a.workers, log=sys.stderr)
            print(f"{len(df)} rows -> {base}/{part}/summary.csv", flush=True)
        return
    if a.task_file:
        t = json.load(open(a.task_file))[a.task_index]
        t["policies"] = [tuple(p) for p in t["policies"]]
        os.makedirs(a.outdir, exist_ok=True)
        pd.DataFrame(run_task(t)).to_csv(os.path.join(a.outdir, f"row_{a.task_index}.csv"), index=False)
        return
    if a.v2:
        tasks = v2_tasks(a.n, a.with_a0)
        name = "v2"
    else:
        fr = json.load(open(a.freeze)) if a.freeze else freeze_defaults()
        if a.pilot:
            tasks = tier0_tasks(fr, range(1001, 1006), seeds=(1,), tier="pilot")
            name = "pilot"
        elif a.tier0:
            tasks = tier0_tasks(fr, range(1, 21))
            name = "tier0"
        elif a.tier0_rep:
            cr = fr["confirm_replica"]
            tasks = tier0_tasks(fr, cr["instances"], seeds=tuple(cr["seeds"]), tier="T0rep")
            name = "tier0_rep"
        elif a.tier1:
            tasks = tier1_tasks(fr)
            name = "tier1"
        elif a.tier1b:
            tasks = tier1b_tasks(fr)
            name = "tier1b"
        elif a.tier2:
            tasks = tier2_tasks(fr)
            name = "tier2"
        elif a.tier2mf:
            tasks = tier2mf_tasks(fr)
            name = "tier2_mixfixed"
        elif a.tier2ls:
            tasks = tier2ls_tasks(fr, loads=tuple(float(x) for x in a.ls_loads.split(",")))
            name = "tier2_loadsweep"
        elif a.tier2nested08:
            tasks = tier2_tasks(fr, chis=(0.8,))
            name = "tier2_nested08"
        elif a.tier3b:
            tasks = tier3b_tasks(fr)
            name = "tier3_m3040"
        elif a.tier3:
            tasks = tier3_tasks(fr)
            name = "tier3"
        else:
            ap.error("choose one of --v2, --pilot, --tier0, --tier0-rep, --tier1/2/3 or --task-file")
    if a.slurm:
        print("task file:", write_slurm(tasks, a.slurm))
        return
    outdir = a.outdir or str(ROOT / "out" / name)
    df = run_tasks(tasks, outdir, a.workers, log=sys.stderr)
    print(f"{len(df)} rows -> {outdir}/summary.csv")


if __name__ == "__main__":
    main()
