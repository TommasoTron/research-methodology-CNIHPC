"""Sensitivity check of the alpha calibration (Azure 2021 trace) to the number of random function groups.

The frozen calibration (faasburst.calibration.main) draws n_draws=200 random groups of n_agg=20 non-periodic functions
(seed 0), keeps only those whose concentration 1/H_cnt is within a factor 1.5 of the instances' target_invH, and takes
alpha_med from the median and alpha* ("high") from the 90th percentile of the groups' c2 (alpha = ((K-1)/c2 - 1)/K, K=60).
Only 5 of the 200 groups qualify. This script repeats exactly the same draws with many more groups (default 10000; with
seed 0 the first 200 draws are the original ones) and reports where the median / p90 land, with bootstrap CIs, the implied
alpha and c2 per level, the level ordering rules (mild/stress are fixed constants, re-checked with order_levels), the
spread of the 200-draw estimate across disjoint blocks of 200 draws, and how much the qualifying groups overlap (there are
only ~411 functions). DESIGN_FREEZE.json is only read, never written.

Checkpoints: one file per chunk of draws (out/calib_sens/partial_XXXXX.json); rerunning the same command resumes.
Run: nice -n 19 env PYTHONPATH=. python3 scripts/calib_high_sensitivity.py --n 10000 --seed 0 [--procs 4] [--out out/calib_sens]
"""
import argparse, glob, json, os, sys, time
from itertools import combinations
import numpy as np
from faasburst import calibration as Cb
from faasburst import arrivals as A

TRACE = "../data/azure2021/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt"
N_AGG, TOL, NMIN_TOTAL = 20, 0.5, 100          # defaults of calibration.aggregate_distribution, as used by main()
KEEP = None; KEYS = None; TARGET = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def draw_indices(n_keys, n, seed):
    """Same RNG sequence as aggregate_distribution: one rng.choice(len(keys), n_agg, replace=False) per draw."""
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(n_keys, size=min(N_AGG, n_keys), replace=False) for _ in range(n)])


def _init(trace):
    global KEEP, KEYS
    series = Cb.load_trace(trace)
    KEEP = {k: t for k, t in series.items() if not Cb.is_periodic(t)}   # main(): default thresholds, alignment check on
    KEYS = list(KEEP)


def run_chunk(args):
    """Evaluates draws [start, start+len(idx)): 1/H_cnt for every draw, c2 only for those passing the filter (as the original)."""
    start, idx, target, path = args
    rows = []
    for j, ii in enumerate(idx):
        sel = [KEYS[i] for i in ii]
        ih = Cb.inv_H(KEEP, sel)
        q = bool(target / (1 + TOL) <= ih <= target * (1 + TOL))
        c2 = Cb.aggregate_c2(KEEP, sel, NMIN_TOTAL) if q else None
        rows.append(dict(i=start + j, idx=[int(x) for x in ii], invH=float(ih), qual=q,
                         c2=(float(c2) if c2 is not None and np.isfinite(c2) else None)))
    tmp = path + ".tmp"
    json.dump(dict(start=start, n=len(rows), rows=rows), open(tmp, "w"))
    os.replace(tmp, path)                     # atomic: a killed run never leaves a half-written checkpoint
    return start, sum(r["qual"] for r in rows)


def boot_ci(x, q, n_boot, seed):
    """Percentile bootstrap CI (2.5-97.5) of the q-th percentile, same resampling as calibration.alpha_levels_from."""
    rng = np.random.default_rng(seed)
    b = [np.percentile(rng.choice(x, len(x)), q) for _ in range(n_boot)]
    return [float(v) for v in np.percentile(b, [2.5, 97.5])]


def clip(x):  # same clipping as alpha_levels_from
    x = np.asarray(x, float); return np.clip(x[np.isfinite(x)], 1e-6, A.K - 1 - 1e-6)


def jaccard_stats(groups, max_pairs=200000, seed=0):
    """Mean pairwise Jaccard / intersection between groups (all pairs, or a random sample of pairs if too many)."""
    sets = [frozenset(g) for g in groups]; n = len(sets)
    if n < 2: return dict(n_groups=n)
    if n * (n - 1) // 2 <= max_pairs: pairs = list(combinations(range(n), 2))
    else:                                     # sample random distinct pairs without building the full list
        rng = np.random.default_rng(seed); a_, b_ = rng.integers(0, n, (2, max_pairs)); m = a_ != b_; pairs = list(zip(a_[m], b_[m]))
    inter = np.array([len(sets[a] & sets[b]) for a, b in pairs]); union = np.array([len(sets[a] | sets[b]) for a, b in pairs])
    return dict(n_groups=n, n_pairs_used=len(pairs), mean_jaccard=float(np.mean(inter / union)), mean_shared_functions=float(inter.mean()),
                frac_pairs_sharing_any=float(np.mean(inter > 0)), max_shared_functions=int(inter.max()),
                n_identical_groups=n - len(set(sets)))


def summarise(rows, n_keys, target, freeze, seed, n_boot, out):
    rows = sorted(rows, key=lambda r: r["i"]); N = len(rows)
    qual = [r for r in rows if r["qual"] and r["c2"] is not None]
    c2 = clip([r["c2"] for r in qual])
    res = dict(n_draws=N, seed=seed, n_agg=N_AGG, tol=TOL, target_invH=target, n_functions_nonperiodic=n_keys,
               n_pass_concentration_filter=sum(r["qual"] for r in rows), n_qualifying=len(qual), qualifying_rate=len(qual) / N, n_boot=n_boot)

    # 1) reproduction of the frozen 200-draw calibration (first 200 draws; identical to the original only with seed 0)
    first = [r for r in rows if r["i"] < 200]
    if len(first) == 200:
        d200 = clip([r["c2"] for r in first if r["qual"] and r["c2"] is not None])
        lv200 = Cb.alpha_levels_from(d200, n_boot=500) if len(d200) else {}
        direct = Cb.aggregate_distribution(KEEP, n_agg=N_AGG, n_draws=200, target_invH=target, tol=TOL, seed=seed, Nmin_total=NMIN_TOTAL)
        keys = ["c2_med", "c2_p90", "alpha_med", "alpha_star", "c2_p90_ci", "alpha_star_ci"]
        res["first200"] = dict(n_qualifying=int(len(d200)), c2_values=sorted(float(v) for v in d200), levels=lv200,
                               matches_aggregate_distribution=bool(np.array_equal(np.sort(clip(direct)), np.sort(d200))),
                               matches_freeze=(bool(all(np.allclose(lv200[k], freeze[k], rtol=1e-12, atol=0) for k in keys)) if lv200 else False))

    # 2) levels from all qualifying groups, with bootstrap CIs (median -> alpha_med, p90 -> alpha* "high")
    lv = Cb.alpha_levels_from(c2, n_boot=n_boot, seed=seed)
    med_ci = boot_ci(c2, 50, n_boot, seed + 1)
    lv["c2_med_ci"] = med_ci; lv["alpha_med_ci"] = [A.alpha_from_c2(med_ci[1]), A.alpha_from_c2(med_ci[0])]
    lv["c2_quantiles"] = {f"p{q}": float(np.percentile(c2, q)) for q in (5, 10, 25, 50, 75, 90, 95, 99)}
    lev = Cb.order_levels(lv["alpha_med"], lv["alpha_star"])
    res["levels_all"] = {**lv, **{k: lev[k] for k in ("alpha_mild", "alpha_stress", "notes")}}
    res["c2_per_level"] = {name: (A.c2_from_alpha(a) if a is not None else None) for name, a in
                           (("mild", lev["alpha_mild"]), ("med", lev["alpha_med"]), ("star", lev["alpha_star"]), ("stress", lev["alpha_stress"]))}
    res["comparison_with_freeze"] = {k: dict(freeze=freeze.get(k), sensitivity=res["levels_all"].get(k),
                                              ratio=(res["levels_all"][k] / freeze[k] if freeze.get(k) else None))
                                     for k in ("c2_med", "c2_p90", "alpha_med", "alpha_star", "alpha_mild", "alpha_stress")}
    res["comparison_with_freeze"]["alpha_star_in_frozen_ci"] = bool(freeze["alpha_star_ci"][0] <= lv["alpha_star"] <= freeze["alpha_star_ci"][1])
    res["comparison_with_freeze"]["frozen_alpha_star_in_new_ci"] = bool(lv["alpha_star_ci"][0] <= freeze["alpha_star"] <= lv["alpha_star_ci"][1])
    res["comparison_with_freeze"]["levels_same_after_order_rules"] = bool(lev["alpha_mild"] == freeze["alpha_mild"] and lev["alpha_stress"] == freeze["alpha_stress"])

    # 3) how variable a 200-draw calibration is: disjoint blocks of 200 consecutive draws
    blocks = []
    for b in range(N // 200):
        v = clip([r["c2"] for r in rows[200 * b:200 * (b + 1)] if r["qual"] and r["c2"] is not None])
        blocks.append(dict(n_qual=int(len(v)), c2_p90=(float(np.percentile(v, 90)) if len(v) else None), c2_med=(float(np.median(v)) if len(v) else None)))
    ok = [x for x in blocks if x["c2_p90"] is not None]
    if ok:
        p90s = np.array([x["c2_p90"] for x in ok]); meds = np.array([x["c2_med"] for x in ok]); nq = np.array([x["n_qual"] for x in blocks])
        res["blocks_of_200"] = dict(n_blocks=len(blocks), n_blocks_with_groups=len(ok),
                                    n_qual_per_block={f"p{q}": float(np.percentile(nq, q)) for q in (5, 50, 95)} | dict(mean=float(nq.mean()), min=int(nq.min()), max=int(nq.max())),
                                    alpha_star={f"p{q}": A.alpha_from_c2(float(np.percentile(p90s, 100 - q))) for q in (5, 50, 95)},
                                    alpha_med={f"p{q}": A.alpha_from_c2(float(np.percentile(meds, 100 - q))) for q in (5, 50, 95)},
                                    frac_blocks_alpha_star_within_factor2_of_freeze=float(np.mean([0.5 <= A.alpha_from_c2(p) / freeze["alpha_star"] <= 2 for p in p90s])))

    # 4) overlap of groups (only ~411 functions)
    gq = [r["idx"] for r in qual]; ga = [r["idx"] for r in rows]
    cnt = np.bincount(np.concatenate(gq), minlength=n_keys) if gq else np.zeros(n_keys, int)
    top = np.argsort(-cnt)[:10]
    exp_shared = N_AGG * N_AGG / n_keys
    res["overlap"] = dict(qualifying=jaccard_stats(gq, seed=seed), all_draws=jaccard_stats(ga, max_pairs=100000, seed=seed),
                          expected_shared_functions_random_pair=exp_shared,
                          expected_jaccard_random_pair_approx=exp_shared / (2 * N_AGG - exp_shared),
                          distinct_functions_in_qualifying=int((cnt > 0).sum()),
                          top10_function_inclusion_frac=[dict(func_index=int(i), frac_of_qualifying_groups=float(cnt[i] / max(len(gq), 1))) for i in top],
                          effective_n_functions=(float(cnt.sum() ** 2 / (cnt ** 2).sum()) if cnt.sum() else None))
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    write_md(res, freeze, out)
    return res


def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def write_md(r, fz, out):
    L = r["levels_all"]; ov = r["overlap"]; cq = ov["qualifying"]; B = r.get("blocks_of_200"); F = r.get("first200", {})
    s = [f"# Sensitivity of the alpha calibration to the number of random groups ({r['n_draws']} draws, seed {r['seed']})", "",
         "Same procedure as `faasburst.calibration.main` (groups of 20 non-periodic functions, concentration filter 1/H within a factor 1.5 "
         f"of target_invH = {r['target_invH']:.3f}); only the number of draws changes. `DESIGN_FREEZE.json` is unchanged; this is a sensitivity check.", "",
         "## Reproduction of the frozen calibration (first 200 draws)",
         f"- Qualifying groups: {F.get('n_qualifying', 'n/a')} of 200; reproduces the frozen values exactly: **{F.get('matches_freeze', 'n/a')}**.", "",
         "## With all draws",
         f"- Qualifying groups: **{r['n_qualifying']}** of {r['n_draws']} ({100 * r['qualifying_rate']:.1f}%).",
         "", "| level | statistic | frozen (200 draws) | this run | 95% bootstrap CI (this run) |", "|---|---|---|---|---|",
         f"| high (alpha*) | c2 p90 | {f(fz['c2_p90'])} | {f(L['c2_p90'])} | {f(L['c2_p90_ci'][0])} to {f(L['c2_p90_ci'][1])} |",
         f"| high (alpha*) | alpha | {f(fz['alpha_star'])} (CI {f(fz['alpha_star_ci'][0])} to {f(fz['alpha_star_ci'][1])}) | {f(L['alpha_star'])} | {f(L['alpha_star_ci'][0])} to {f(L['alpha_star_ci'][1])} |",
         f"| median | c2 p50 | {f(fz['c2_med'])} | {f(L['c2_med'])} | {f(L['c2_med_ci'][0])} to {f(L['c2_med_ci'][1])} |",
         f"| median | alpha | {f(fz['alpha_med'])} | {f(L['alpha_med'])} | {f(L['alpha_med_ci'][0])} to {f(L['alpha_med_ci'][1])} |",
         f"| mild | alpha (fixed rule) | {fz['alpha_mild']} | {L['alpha_mild']} | - |",
         f"| stress | alpha (fixed rule) | {fz['alpha_stress']} | {L['alpha_stress']} | - |", "",
         f"Mild and stress are not percentiles: they are fixed constants (16 and 0.25, moved by the collision rules of `order_levels`). "
         f"Notes from the ordering rules in this run: {'; '.join(L['notes']) or 'none'}. Same mild/stress as frozen: {r['comparison_with_freeze']['levels_same_after_order_rules']}.",
         f"New alpha* / frozen alpha* = {f(r['comparison_with_freeze']['alpha_star']['ratio'], 2)}; new alpha* inside the frozen CI: {r['comparison_with_freeze']['alpha_star_in_frozen_ci']}; "
         f"frozen alpha* inside the new CI: {r['comparison_with_freeze']['frozen_alpha_star_in_new_ci']}.", ""]
    if B:
        s += ["## How much a 200-draw calibration can move",
              f"Over {B['n_blocks']} disjoint blocks of 200 draws ({B['n_blocks_with_groups']} with at least one qualifying group): qualifying groups per block "
              f"median {B['n_qual_per_block']['p50']:.0f} (range {B['n_qual_per_block']['min']} to {B['n_qual_per_block']['max']}); "
              f"alpha* 5th/50th/95th percentile across blocks {f(B['alpha_star']['p5'])} / {f(B['alpha_star']['p50'])} / {f(B['alpha_star']['p95'])}; "
              f"share of blocks within a factor 2 of the frozen alpha*: {100 * B['frac_blocks_alpha_star_within_factor2_of_freeze']:.0f}%.", ""]
    s += ["## Overlap between groups (read narrower intervals with caution)",
          f"There are only {r['n_functions_nonperiodic']} non-periodic functions, so groups share functions and are not independent samples. "
          f"Among the {cq.get('n_groups')} qualifying groups: mean pairwise Jaccard {f(cq.get('mean_jaccard'))}, mean {f(cq.get('mean_shared_functions'), 2)} shared functions per pair "
          f"({100 * cq.get('frac_pairs_sharing_any', 0):.0f}% of pairs share at least one), identical groups {cq.get('n_identical_groups')}. "
          f"Random pairs of groups (all draws): Jaccard {f(ov['all_draws'].get('mean_jaccard'))}, {f(ov['all_draws'].get('mean_shared_functions'), 2)} shared functions. "
          f"The qualifying groups use {ov['distinct_functions_in_qualifying']} distinct functions (effective number {f(ov['effective_n_functions'], 1)}); "
          f"the most frequent function is in {100 * ov['top10_function_inclusion_frac'][0]['frac_of_qualifying_groups']:.0f}% of them. "
          "The bootstrap treats groups as independent, so the CIs above are too narrow; the real information is bounded by the few functions that make groups pass the filter.", ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--out", default="out/calib_sens"); ap.add_argument("--trace", default=TRACE)
    a = ap.parse_args(); procs = max(1, min(4, a.procs)); os.makedirs(a.out, exist_ok=True)
    freeze = json.load(open("DESIGN_FREEZE.json")); target = float(freeze["target_invH"])
    log(f"start n={a.n} seed={a.seed} procs={procs} chunk={a.chunk} out={a.out} pid={os.getpid()}")
    _init(a.trace); log(f"trace loaded: {len(KEYS)} non-periodic functions, target_invH={target:.4f}")
    idx = draw_indices(len(KEYS), a.n, a.seed)
    meta = dict(n=a.n, seed=a.seed, chunk=a.chunk, n_keys=len(KEYS), target_invH=target, n_agg=N_AGG, tol=TOL)
    mp = os.path.join(a.out, "meta.json")
    if os.path.exists(mp) and json.load(open(mp)) != meta:
        sys.exit(f"{mp} has different settings {json.load(open(mp))}: use another --out or delete the folder")
    json.dump(meta, open(mp, "w"), indent=1)
    todo = [(s, idx[s:s + a.chunk], target, os.path.join(a.out, f"partial_{s:05d}.json")) for s in range(0, a.n, a.chunk)]
    done = [t for t in todo if os.path.exists(t[3])]; todo = [t for t in todo if not os.path.exists(t[3])]
    log(f"chunks: {len(done)} already done (resumed), {len(todo)} to run"); t0 = time.time(); k = 0
    if todo:
        if procs > 1:
            import multiprocessing as mpc
            with mpc.get_context("fork").Pool(procs) as pool:        # fork: workers inherit the loaded trace
                for s, nq in pool.imap_unordered(run_chunk, todo):
                    k += 1; el = time.time() - t0
                    log(f"chunk {s}-{s + a.chunk - 1} done ({nq} qualifying); {k}/{len(todo)} chunks, elapsed {el:.0f}s, ETA {el / k * (len(todo) - k):.0f}s")
        else:
            for t in todo:
                s, nq = run_chunk(t); k += 1; el = time.time() - t0
                log(f"chunk {s}-{s + a.chunk - 1} done ({nq} qualifying); {k}/{len(todo)} chunks, elapsed {el:.0f}s, ETA {el / k * (len(todo) - k):.0f}s")
    rows = []
    for p in sorted(glob.glob(os.path.join(a.out, "partial_*.json"))): rows += json.load(open(p))["rows"]
    assert len(rows) == a.n and sorted(r["i"] for r in rows) == list(range(a.n)), "missing draws"
    log("all draws done; summarising (bootstrap)")
    r = summarise(rows, len(KEYS), target, freeze, a.seed, a.n_boot, a.out)
    L = r["levels_all"]
    log(f"DONE: {r['n_qualifying']} qualifying; alpha*={L['alpha_star']:.4f} (CI {L['alpha_star_ci'][0]:.4f}-{L['alpha_star_ci'][1]:.4f}) vs frozen {freeze['alpha_star']:.4f}; "
        f"alpha_med={L['alpha_med']:.4f} vs {freeze['alpha_med']:.4f}; first200 matches freeze: {r.get('first200', {}).get('matches_freeze')}")
    log(f"wrote {a.out}/summary.json and {a.out}/summary.md")


if __name__ == "__main__":
    main()
