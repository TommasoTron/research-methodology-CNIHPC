# Sensitivity of the alpha calibration to the number of random groups (10000 draws, seed 0)

Same procedure as `faasburst.calibration.main` (groups of 20 non-periodic functions, concentration filter 1/H within a factor 1.5 of target_invH = 11.045); only the number of draws changes. `DESIGN_FREEZE.json` is unchanged; this is a sensitivity check.

## Reproduction of the frozen calibration (first 200 draws)
- Qualifying groups: 5 of 200; reproduces the frozen values exactly: **True**.

## With all draws
- Qualifying groups: **357** of 10000 (3.6%).

| level | statistic | frozen (200 draws) | this run | 95% bootstrap CI (this run) |
|---|---|---|---|---|
| high (alpha*) | c2 p90 | 5.370 | 4.101 | 3.952 to 5.680 |
| high (alpha*) | alpha | 0.166 (CI 0.116 to 1.079) | 0.223 | 0.156 to 0.232 |
| median | c2 p50 | 0.997 | 0.990 | 0.867 to 1.103 |
| median | alpha | 0.970 | 0.976 | 0.875 to 1.117 |
| mild | alpha (fixed rule) | 16.0 | 16.0 | - |
| stress | alpha (fixed rule) | 0.1 | 0.1 | - |

Mild and stress are not percentiles: they are fixed constants (16 and 0.25, moved by the collision rules of `order_levels`). Notes from the ordering rules in this run: collisione: stress 0.25 -> 0.1. Same mild/stress as frozen: True.
New alpha* / frozen alpha* = 1.34; new alpha* inside the frozen CI: True; frozen alpha* inside the new CI: True.

## How much a 200-draw calibration can move
Over 50 disjoint blocks of 200 draws (50 with at least one qualifying group): qualifying groups per block median 7 (range 3 to 11); alpha* 5th/50th/95th percentile across blocks 0.104 / 0.240 / 0.693; share of blocks within a factor 2 of the frozen alpha*: 78%.

## Overlap between groups (read narrower intervals with caution)
There are only 411 non-periodic functions, so groups share functions and are not independent samples. Among the 357 qualifying groups: mean pairwise Jaccard 0.029, mean 1.10 shared functions per pair (69% of pairs share at least one), identical groups 0. Random pairs of groups (all draws): Jaccard 0.025, 0.97 shared functions. The qualifying groups use 394 distinct functions (effective number 347.6); the most frequent function is in 16% of them. The bootstrap treats groups as independent, so the CIs above are too narrow; the real information is bounded by the few functions that make groups pass the filter.
