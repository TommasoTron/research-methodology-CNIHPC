"""Exploratory post hoc: SEPTM (SEPT with the oracle per-function mean) on the confirm100 cells main/mf07/m10.

SAME instances (5001-5100) and seeds (31, 32) as confirm100.
Policies per task: FIFO, SEPT, SPT, SEPTM (analytic mean), SEPTME (empirical mean, sensitivity).
Part main: only the labels A0 and A3_star. Output: out/septm/<part>/summary.csv.
Usage: nice -n 19 python scripts/septm_run.py [--parts main,mf07,m10] [--instances 5001 5002 ...]
       [--workers 4] [--outdir out/septm]
"""
import argparse
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from faasburst import ROOT, run as R

POL = [("FIFO", {}), ("SEPT", {}), ("SPT", {}), ("SEPTM", {}), ("SEPTME", {})]
PARTS = ("main", "mf07", "m10")


def tasks(fr, part, instances, seeds):
    if part == "main":
        ts = [t for t in R.confirm100_main_tasks(fr, instances, seeds) if t["label"] in ("A0", "A3_star")]
    else:
        ts = R.confirm100_ext_tasks(fr, part, instances, seeds)
    return [{**t, "policies": POL} for t in ts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--instances", type=int, nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--outdir", default=str(ROOT / "out" / "septm"))
    a = ap.parse_args()
    fr = json.load(open(ROOT / "DESIGN_FREEZE.json"))
    for part in a.parts.split(","):
        assert part in PARTS, part
        ts = tasks(fr, part, tuple(a.instances or R.C100_INSTANCES), tuple(a.seeds or R.C100_SEEDS))
        df = R.run_tasks(ts, os.path.join(a.outdir, part), a.workers, log=sys.stderr)
        print(f"{part}: {len(df)} rows -> {a.outdir}/{part}/summary.csv")


if __name__ == "__main__":
    main()
