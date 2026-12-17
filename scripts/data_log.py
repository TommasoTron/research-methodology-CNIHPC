"""Data log: invocations at chi=0.9 for instances 1..20, realised chi, check of the duration CDF
inversion, and the
fraction of zero durations. Needs out/data (preprocessed 2021 trace), which is not shipped.
Usage: nice -n 19 python scripts/data_log.py  -> out/logs/data_log.json
"""

import sys, os, json
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from faasburst import data, durations as D, instance as I, arrivals as A

inst = []
for s in range(1, 21):
    ch = I.build_chain(s)
    d = I.instance_data(ch, 0.9)
    inst.append(
        dict(
            instance=s,
            day=ch.day,
            t1=ch.t1,
            functions=int(len(d["rows"])),
            invocations=int(d["counts"].sum()),
            chi_real={str(c): ch.levels[c]["chi_real"] for c in I.GRID},
        )
    )
inv = np.array([i["invocations"] for i in inst])
# CDF check: max deviation at the 7 percentiles over 200 functions (day 1), and empirical
# percentiles for one function
c, pct, keys = data.load(1)
rows = np.nonzero((np.diff(pct, axis=1) > 0).all(1))[0][:200]
dev = max(float(np.max(np.abs(D.invert(np.tile(pct[j], (7, 1)), D.LEVELS) - pct[j]))) for j in rows)
j = rows[0]
u = np.random.default_rng(0).random(400000)
emp = np.percentile(D.invert(np.tile(pct[j], (len(u), 1)), u), [1, 25, 50, 75, 99])
# fraction of invocations with p == 0 at chi=0.9
z = []
for s in (1, 2, 3):
    d = I.instance_data(I.build_chain(s), 0.9)
    g = A.generate(d, "A0", 1)
    z.append(float((g["p"] == 0).mean()))
out = dict(instances=inst)
out["invocations_at_chi_0.9"] = dict(
    min=int(inv.min()), median=float(np.median(inv)), max=int(inv.max()), mean=float(inv.mean())
)
out["cdf_check"] = dict(
    max_abs_dev_at_percentiles_ms=dev,
    quantum_ms=1 / 1024,
    example_function_percentiles=pct[j][1:6].tolist(),
    example_empirical=emp.tolist(),
)
out["fraction_p_zero_in_instances_chi0.9_seeds123"] = z
out["stats_json"] = {
    k: v
    for k, v in json.load(open(os.path.join(ROOT, "out", "data", "stats.json"))).items()
    if k != "days"
}
os.makedirs(os.path.join(ROOT, "out", "logs"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "out", "logs", "data_log.json"), "w"), indent=1)
print(out["invocations_at_chi_0.9"], out["cdf_check"]["max_abs_dev_at_percentiles_ms"], z)
