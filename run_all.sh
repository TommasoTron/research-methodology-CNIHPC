#!/usr/bin/env bash
# Build the engine and run the tests.
# With "full", also rerun the whole pipeline (needs the raw traces, see README).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.
N="nice -n 19"
W="--workers 4"
F="--freeze DESIGN_FREEZE.json"

# engine
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=
$N make -C engine/build -j4

# tests (the long generator check is skipped unless V3_FULL=1)
$N python -m pytest tests -q

[ "${1:-}" = "full" ] || exit 0

# fuzz test: fast engine vs brute-force Algorithm 1
$N python tests/fuzz_fast_vs_brute.py 1500

# preprocess the 2019 trace, calibrate on the 2021 trace (raw data, slow)
$N python -m faasburst.data
$N python -m faasburst.calibration --out DESIGN_FREEZE.json \
    --trace ../data/azure2021/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt
$N python scripts/data_log.py

# reproduction of the base experiment
$N python -m faasburst.run --v2 --n 20 --with-a0 $W --outdir out/v2
$N python scripts/v2_eval.py

# pilot; this step overwrites the delta fields of DESIGN_FREEZE.json
$N python -m faasburst.run --pilot $F $W
$N python scripts/pilot_delta.py

# first 20-instance run, replication, other tiers
for t in tier0 tier0-rep tier1 tier2 tier3 tier1b tier1c; do
    $N python -m faasburst.run --$t $F $W
done
$N python scripts/tier0_eval.py out/tier0
$N python scripts/tier0_eval.py out/tier0_rep
$N python scripts/tiers_eval.py 1 1b
$N python scripts/tier1b_prime_eval.py out/tier1c

# exploratory load and core sweeps
for t in tier2mf tier2ls tier2nested08 tier3b; do
    $N python -m faasburst.run --$t $F $W
done
$N python scripts/scope_paper_core.py
$N python scripts/scope_queueing.py

# duration-model sensitivity
for v in base pct6 forward pct6_forward; do
    FIFO_OUT=fifo_test_alpha_new $N python scripts/fifo_test.py $v 4
done
FIFO_OUT=fifo_test_alpha_new python scripts/fifo_test.py summary

# 100-instance runs
$N python -m faasburst.run --confirm100-pilot $F $W
$N python -m faasburst.run --confirm100 $F $W
$N python -m faasburst.run --confirm100 $F $W \
    --c100-parts nested07,nested08,mf07,ls075,ls0825,chi10,m10,m3040
$N python scripts/confirm100_eval.py

# numbers and figures for the report (order matters)
$N python scripts/report_values.py
$N python scripts/report_extra.py
$N python scripts/report_values_c100.py
python figures/make_report_figs.py
python figures/make_dose_fig2.py
