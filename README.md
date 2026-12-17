# research-methodology-CNIHPC

Code and outputs for the KTH II2202 report on FaaS scheduling under bursty arrivals.

## Files

```
engine/      C++ simulator
faasburst/   Python package: data, generators, runner, analysis
scripts/     evaluation scripts
figures/     figure scripts and PDFs
out/         outputs of every run
tests/       test suite
```

## Run

```
pip install -r requirements.txt
./run_all.sh          # build and test
./run_all.sh full     # rerun all experiments (slow)
```

Raw Azure traces (only for preprocessing): https://github.com/Azure/AzurePublicDataset, in `../data/`.
