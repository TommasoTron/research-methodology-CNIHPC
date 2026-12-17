"""Build figures/trace2021_windows.npz, the data behind Fig. 1a, from the raw Azure Functions 2021 trace.

Run from the repo root (a few minutes):
    python figures/make_trace2021_fig.py path/to/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt

It redraws the random function groups used by faasburst.calibration (same seed and concentration
filter), takes the
group whose c2 is closest to the median (c2_med) and to the 90th percentile (c2_p90) frozen in
DESIGN_FREEZE.json, and
stores per-second arrival counts for three consecutive minutes, chosen at random (seeded) among
windows with at
least 30 calls in each minute. Only 5 groups pass the concentration filter, so the closest group to
c2_p90 is the
most bursty one.
"""

import json, sys
import numpy as np
from faasburst import calibration as Cb

TRACE = sys.argv[1]
OUT = "figures/trace2021_windows.npz"
FZ = json.load(open("DESIGN_FREEZE.json"))

series = Cb.load_trace(TRACE)
keep = {k: t for k, t in series.items() if not Cb.is_periodic(t)}

# same draws as aggregate_distribution(keep, target_invH=...) with its defaults (20 functions, 200
# draws, seed 0)
rng = np.random.default_rng(0)
keys = list(keep)
groups = []
for _ in range(200):
    sel = [keys[i] for i in rng.choice(len(keys), size=min(20, len(keys)), replace=False)]
    if not (FZ["target_invH"] / 1.5 <= Cb.inv_H(keep, sel) <= FZ["target_invH"] * 1.5):
        continue
    v = Cb.aggregate_c2(keep, sel, 100)
    if np.isfinite(v):
        groups.append((v, sel))
c2s = np.array([g[0] for g in groups])

res = {}
for name, target in (("med", FZ["c2_med"]), ("top", FZ["c2_p90"])):
    v, sel = groups[int(np.argmin(np.abs(c2s - target)))]
    t = np.sort(np.concatenate([keep[k] for k in sel]))
    minute = np.floor(t / 60).astype(np.int64)
    cnt = np.bincount(minute)
    ok = np.flatnonzero((cnt[:-2] >= 30) & (cnt[1:-1] >= 30) & (cnt[2:] >= 30))
    m0 = int(np.random.default_rng(1).choice(ok))
    w = t[(t >= 60 * m0) & (t < 60 * (m0 + 3))] - 60 * m0
    res[name + "_h"] = np.bincount(np.floor(w).astype(int), minlength=180)[:180]
    res[name + "_n"] = cnt[m0 : m0 + 3]
    res[name + "_c2"] = v

np.savez(OUT, **res)
print(f"{len(groups)} groups, wrote {OUT}")
