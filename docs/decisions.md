# Decision log

Dated record of the choices that affect the reported results. Numbers in brackets are the entry numbers of the original working log (D1-D9 for the first batch), kept so a choice can be traced. Entries only about tooling, resources or process are left out. Results quoted from before 24 Nov come from the earlier duration model (see [45]) and were all regenerated afterwards.

## Before any data (plan of 1 Oct, first implementation 19 Nov)

- [D1] One simulator, in C++17, with a Python reference only for the round-robin check.
- [D2] Uniform baseline A0 spreads the exact count of the trace uniformly over the minute. A0' follows the base paper literally (cumulated exponential gaps, keeping those under 60 s, so the count is Poisson). A0' is the main condition in the reproduction, A0 a sensitivity [17].
- [D3] A1 draws one Dirichlet weight vector per (function, minute); A3 one per (node, minute), with the same uniform draws as A0.
- [D4] The duration of an invocation is seeded by (day, function, minute, index) only, so it is identical in every run.
- [D5] R2: consecutive batches of size round(1 + (N-1)c2/(K-1)), batch starts iid, arrivals within 10 ms. R1: K = 600 bins with the one-second c2 of A3, which gives a 1.5% structural offset [10]. R2 cannot hit c2 within 5% for N around 10 [11].
- [D6] SERPT estimates the residual from the last 1000 executions of the function, with a global fallback; exact computation with a Fenwick tree.
- [D8] Low load level: the largest grid value with chi * r_p95 <= 0.8, else 0.08.
- [D9] Durations from a piecewise-linear CDF through the trace percentiles; minimum duration 1 ms for stretch (10 ms as sensitivity).
- [1] Durations are quantised to multiples of 2^-10 ms so that sums are exact and the fast and brute-force engines agree bit for bit. Error under 0.5 microseconds.
- [2, 3] Ties between simultaneous completions are broken by job index (found by the fuzz test); RR quantum boundaries are lazy.
- [4] Queueing check of RR uses quantum 0.002 E[S]; at larger quanta the O(q) bias against processor sharing exceeds the test interval.
- [8] The plan's expression for the node-level burstiness of A1 was wrong. The exact unbiased form is E[c2hat] = c2 * H * N/(N-1) with H = sum N_j(N_j-1)/N^2, checked by Monte Carlo [23]. Generator checks pass within 5% or |z| < 3 where one minute is too noisy [9].
- [13] Instances for different loads are a nested chain; at each level the same permutation is rescanned from the start, which favours small functions at low loads.
- [14] Zero-length durations occur (11.6% of rows have a 0th percentile of 0); a zero-length job completes at arrival.
- [15] r_p95 is computed at a fixed N = 4000 arrivals per minute, so the low level is approximate for instances with other N.
- [16] V2 criterion 4 has no threshold in the plan; we use SERPT/SRPT <= 1.5 on the median.
- [22] The median of the stretch is the lower middle element for even n.

## Calibration and first runs (19-21 Nov)

- [27] Calibration on the 2021 trace (14 days, 424 functions, 1.98 M invocations; arrival = end - duration; periodic functions dropped by coefficient of variation). Levels: alpha* 0.288 (interval 0.23 to 0.44), median level 1.14, mild 16, stress 0.1. The result moves by about a factor 2 with the periodicity cutoff.
- [28, 31] The plan gives one delta, from a 5-instance pilot. We first took the maximum over the four pair-metric combinations (0.304), then one delta per combination [31]. The decision rule takes a scalar or one delta per combination.
- [29] First 20-instance run (tier0) read "rejected, advantage shrinks" for SEPT/FIFO under either delta.
- [33] Low level moved from 0.08 to 0.05; the lower levels are built by independent first-fit, not nested in the grid chain.
- [34] Replication on new instances (2001-2020, seeds 3-4) defined in the freeze file before it ran.
- [36, 38, 40] Tier 1, 2, 3 on instances 1-20. The A1/A3 comparison uses quantile bins over the common range of c2hat, at least 10 runs per condition and bin.
- [41] Raising run (tier1b), exploratory: A1 with alpha chosen per instance so its c2hat equals that of A3. Protocol written and hashed before the run. At the high level 10 of 20 instances could not be matched (generator limit), at the median level all 20 could.
- [43, 44] Lowering run (tier1c, instances 3001-3040, seeds 21-22): protocol hashed on 21 Nov before the first run; inverse matching (A3 weakened to the c2hat of A1), one-sided test for SEPT/FIFO, equivalence test for SERPT/RR-10, Holm over four. The form of the test was chosen after seeing the raising run. Run on 21 Nov, no amendment. It was rerun with the final duration model after [45] with the same outcomes.

## Change of duration model (24-25 Nov)

- [45] The FIFO sensitivity test showed that with the base paper's six duration percentiles (no p99) and one forward pass for instance selection (its Algorithm 4), the reproduction passes all six criteria, against five with seven percentiles and rescanning. We switched the default to the paper's model on 24 Nov, after seeing results, recalibrated, and reran everything. The old model is kept as a sensitivity (`FAASBURST_PCT6=0 FAASBURST_SELECT=rescan`; `out/fifo_test_alpha_new`). The frozen design (`DESIGN_FREEZE.json`, 24 Nov) was written before the replication ran.
- [46] Energy estimate: the 19 Nov timings are frozen from the archive, the 24 Nov ones are added.
- [47] Tier 2 at fixed function mix (tier2_mixfixed), exploratory, not preregistered: the 20 instances of the first run, scaled to load 0.70 by thinning, to separate the effect of load from the change of mix in the nested chain.

## Exploratory work after the first main results (Dec)

- [48] Load sweep at fixed mix (loads 0.75, 0.80, 0.85) and a nested point at 0.80, to locate where the sign of the SEPT/FIFO flow-time shift changes. Linear interpolation puts it near load 0.83 on 20 instances; the interval is rough and nothing is corrected for multiple comparisons.
- [49] Comparison against the base paper's core-count axis, analysis only. Its text gives no numbers for that figure.
- [50] Cores 30 and 40 added (tier3_m3040) to see where the shift fades.
- [51] 100-instance runs, after the 20-instance runs and before launch: new pilot (instances 4001-4020, seed 30), main run on instances 5001-5100, seeds 31-32; n = 100 fixed before launch, no reruns. The pilot gives a delta scaled to n = 100; the plan's 5-instance delta is kept as a sensitivity and the freeze file is not changed. No overlap with earlier ids or seeds (`tests/test_confirm100.py`).
- [52] Remaining RQ3 cells on the same 100 instances and seeds: nested 0.7 and 0.8, fixed mix 0.7, loads 0.75 and 0.825, load 1.0, 10, 30, 40 cores. Exploratory, post hoc, not in the default parts.
- [55] SEPTM, exploratory, post hoc (17 Dec), added after seeing the results and prompted by feedback at the in-class review: split the loss of SEPT against SPT into within-function variability and insufficient history / completion bias. SEPTM is non-preemptive SEPT with priority = the analytic mean of the function's duration distribution, sum_k (l_{k+1} - l_k)(v_k + v_{k+1}) / 2 over the same levels and values as `durations.invert()` (p99 dropped, monotone accumulate; `durations.analytic_mean`). It is computed in Python per function and passed to the engine with `--fmean` (float64 file, one value per function; only SEPTM needs it, other policies and inputs are unchanged). Constant priority, no history, no global fallback; grouped queue, ties (position, r, i) and dispatch as SEPT. Sensitivity SEPTME: empirical mean of p over all invocations of the function in the instance (no `--fmean`). Cells: confirm100 main (only A0 and A3_star), mf07 and m10, same instances 5001-5100 and seeds 31-32; policies FIFO, SEPT, SPT, SEPTM, SEPTME. AF is primary, AS secondary and read separately. Components of D(SEPT/FIFO) (A3_star vs A0, mean of logs as `analysis.D_i`, additive per instance): ordering = SPT/FIFO; learned_vs_true_mean = SEPT/SEPTM (cold start + completion bias); within_function_variability = SEPTM/SPT. Only keys (instance, seed, label) present for all policies; 10000 bootstrap resamples per component, paired by instance (same indices), seed 0. Reading rule, fixed before the run: a component carries the cost of SEPT's estimation if |D| > 0.095 and it is more than half of D(SEPT/SPT); otherwise it is mixed (also, by construction, when D(SEPT/SPT) <= 0). Checks: per-instance additivity <= 1e-9, row-by-row regression of FIFO/SEPT/SPT against `out/confirm100`, published Dbar(SEPT/FIFO, AF) (-0.357 mf07, +0.246 main, +0.269 m10) to 3 decimals, share of invocations from functions with <= 2 invocations. Code: `Policy::SEPTM/SEPTME`, `SeptMeanEst`, Python port, `scripts/septm_run.py`, `scripts/septm_eval.py` -> `out/septm/summary.json`, `tests/test_septm.py`. No existing analysis rule changes (test family, delta, decisions, instances and seeds unchanged); SEPTM does not enter the confirmatory tests.
- [56] Fix in `scripts/report_values_c100.py`: the primary delta is rescaled to the number of instances of the run judged (x sqrt(100/n), since delta = 2 sd/sqrt(n)); before, the n = 100 value was also applied to the 20-instance replication. `out/confirm100/report_values_c100.json` regenerated.

## Decision rule

- [18] The joint rule: opposite signs of the two metrics for a pair give "mixed"; a shift above +delta gives "rejected (advantage shrinks)"; all within +-delta "rejected (unchanged)"; all below -delta "supported", and only if the dose-response is available and not increasing, otherwise "undetermined". This order was fixed in the plan. One delta per combination, the 10% margin (|D| > 0.095), the per-pair verdicts and the choice of n = 100 were set after the first main run and are sensitivities.

## Validation

- Fuzz test: 1500 random instances, no difference between the fast engine and brute-force Algorithm 1 (FIFO, SPT, SRPT, SEPT, SERPT; RR against an eager reference) [7]. For SEPT the estimator is shared with the brute-force mode, so there the test checks queues and fallback, not the mean.
- Queueing: M/M/4 against Erlang C +0.26%, M/H2/1 (CV2 = 4) against Pollaczek-Khinchine -0.22%, RR against processor sharing -0.08%, at 10^6 jobs.
- Power of the V1 criterion: a correct engine fails it in 0 to 25% of runs at 10^5 jobs; the binding check is the interval at 10^6 jobs [5].
- Generator (V3): all checks pass except the CU-KS power of A3 at alpha = 4, N = 1000, 79.7% against 80% (interval about +-2.5%; an independent implementation gives 78.7%). The threshold was not relaxed [12].
- Test suite: 173 passed, 14 skipped (including `tests/test_septm.py`).
