"""Preprocessing of the Azure Functions 2019 trace.

Filters: (1) drop every row of functions that appear in more than one row on the same day (invocations or
durations); (2) keep Trigger == http only; (3) drop functions without duration data; (4) join on
(day, HashOwner, HashApp, HashFunction).
Output in out/data/: counts_dDD.npy (functions x 1440, uint32), pct_dDD.npy, keys_dDD.npy and stats.json.
"""
import json, os, sys
import numpy as np, pandas as pd
from . import ROOT

DATA = ROOT.parent / "data" / "azure2019"
OUT = ROOT / "out" / "data"
KEY = ["HashOwner", "HashApp", "HashFunction"]
PCOLS = ["percentile_Average_0", "percentile_Average_1", "percentile_Average_25", "percentile_Average_50",
         "percentile_Average_75", "percentile_Average_99", "percentile_Average_100"]


def load_day(d):
    inv = pd.read_csv(DATA / f"invocations_per_function_md.anon.d{d:02d}.csv")
    dur = pd.read_csv(DATA / f"function_durations_percentiles.anon.d{d:02d}.csv")
    stats = {"day": d, "inv_rows": len(inv), "dur_rows": len(dur)}
    dup_inv = inv.duplicated(KEY, keep=False)
    dup_dur = dur.duplicated(KEY, keep=False)
    dupkeys = pd.concat([inv.loc[dup_inv, KEY], dur.loc[dup_dur, KEY]]).drop_duplicates()
    stats["dup_functions_inv"] = int(inv.loc[dup_inv, KEY].drop_duplicates().shape[0])
    stats["dup_functions_dur"] = int(dur.loc[dup_dur, KEY].drop_duplicates().shape[0])
    dupkeys["_d"] = 1
    inv = inv.merge(dupkeys, on=KEY, how="left")
    inv = inv[inv["_d"].isna()].drop(columns="_d")
    dur = dur.merge(dupkeys, on=KEY, how="left")
    dur = dur[dur["_d"].isna()].drop(columns="_d")
    stats["rows_after_dedup"] = len(inv)
    http = inv[inv["Trigger"] == "http"]
    stats["http_rows"] = len(http)
    j = http.merge(dur[KEY + ["Average", "Count"] + PCOLS], on=KEY, how="inner")
    stats["joined_rows"] = len(j)
    minute_cols = [str(k) for k in range(1, 1441)]
    counts = j[minute_cols].to_numpy(dtype=np.uint32)
    pct = j[PCOLS].to_numpy(dtype=np.float64)
    keys = j[KEY].to_numpy(dtype=object)
    return counts, pct, keys, stats


def build(days=range(1, 15), verbose=True):
    OUT.mkdir(parents=True, exist_ok=True)
    allstats = []
    funcs = set()
    total = 0
    for d in days:
        counts, pct, keys, st = load_day(d)
        np.save(OUT / f"counts_d{d:02d}.npy", counts)
        np.save(OUT / f"pct_d{d:02d}.npy", pct)
        np.save(OUT / f"keys_d{d:02d}.npy", keys.astype("U64"))
        allstats.append(st)
        total += st["joined_rows"]
        funcs.update(map(tuple, keys))
        if verbose:
            print(st, flush=True)
    zr = {"rows": 0, "p0_zero": 0, "p50_zero": 0, "p100_zero": 0}
    zf = set()
    for d in days:
        pc = np.load(OUT / f"pct_d{d:02d}.npy")
        kk = np.load(OUT / f"keys_d{d:02d}.npy")
        zr["rows"] += len(pc)
        zr["p0_zero"] += int((pc[:, 0] == 0).sum())
        zr["p50_zero"] += int((pc[:, 3] == 0).sum())
        zr["p100_zero"] += int((pc[:, 6] == 0).sum())
        zf.update(map(tuple, kk[pc[:, 3] == 0]))
    zr["frac_rows_p0_zero"] = zr["p0_zero"] / zr["rows"]
    zr["frac_rows_p50_zero"] = zr["p50_zero"] / zr["rows"]
    zr["frac_rows_p100_zero"] = zr["p100_zero"] / zr["rows"]
    zr["frac_functions_with_p50_zero"] = len(zf) / len(funcs)
    counters = {
        "inv_rows": sum(s["inv_rows"] for s in allstats),
        "dur_rows": sum(s["dur_rows"] for s in allstats),
        "functions_dup_in_inv": sum(s["dup_functions_inv"] for s in allstats),
        "functions_dup_in_dur": sum(s["dup_functions_dur"] for s in allstats),
        "rows_removed_dup_filter": sum(s["inv_rows"] - s["rows_after_dedup"] for s in allstats),
        "rows_removed_not_http": sum(s["rows_after_dedup"] - s["http_rows"] for s in allstats),
        "rows_removed_no_duration": sum(s["http_rows"] - s["joined_rows"] for s in allstats),
        "rows_final": total,
    }
    # paper_* are the counts reported in the reference paper, kept for comparison only
    summ = {
        "filter_counters": counters, "zero_duration": zr, "records_total": total,
        "unique_functions": len(funcs), "paper_records": 199524, "paper_functions": 30325,
        "records_rel_diff": total / 199524 - 1, "functions_rel_diff": len(funcs) / 30325 - 1,
        "within_1pct": bool(abs(total / 199524 - 1) <= 0.01 and abs(len(funcs) / 30325 - 1) <= 0.01),
        "records_after_dedup_total": sum(s["rows_after_dedup"] for s in allstats),
        "http_rows_total": sum(s["http_rows"] for s in allstats),
        "paper_http_rows": 200194, "days": allstats,
    }
    json.dump(summ, open(OUT / "stats.json", "w"), indent=1, default=str)
    if verbose:
        print({k: v for k, v in summ.items() if k != "days"})
    return summ


def load(d):
    """Day d: (counts [F,1440] uint32, pct [F,7] float64, keys [F,3] str)."""
    return np.load(OUT / f"counts_d{d:02d}.npy"), np.load(OUT / f"pct_d{d:02d}.npy"), np.load(OUT / f"keys_d{d:02d}.npy")


if __name__ == "__main__":
    build()
