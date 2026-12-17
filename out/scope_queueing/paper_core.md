# Number of cores, A0 (uniform arrivals) vs Przybylski et al. 2021 Fig. 6 (exploratory)

R = data-driven/baseline, geometric mean over the 20 instances (seed mean per instance), A0, chi=0.9. Paper: box medians (approximate, read off the figure; 20 instances, Poisson arrivals).

| pair, metric | m=10 | m=20 | m=50 | paper m=10/20/50/100 (approx.) |
|---|---|---|---|---|
| SEPT/FIFO AF | 0.1629 | 0.1612 | 0.2789 | 0.09/0.12/0.11/0.3 |
| SEPT/FIFO AS | 0.03031 | 0.0169 | 0.01638 | 0.013/0.01/0.006/0.009 |
| SERPT/RR-10 AF | 0.7294 | 0.7641 | 0.8728 | 0.75/0.73/0.85/0.95 |
| SERPT/RR-10 AS | 0.253 | 0.3323 | 0.5735 | 0.35/0.4/0.5/0.85 |
| SPT/FIFO AF | 0.09095 | 0.1062 | 0.223 | n/a |
| SPT/FIFO AS | 0.01478 | 0.007326 | 0.005851 | 0.003/0.002/0.0015/0.003 |
| SRPT/RR-10 AF | 0.6303 | 0.7075 | 0.8441 | n/a |
| SRPT/RR-10 AS | 0.1823 | 0.2952 | 0.5345 | 0.22/0.3/0.5/0.85 |

Median over instances of (policy metric)/(RR-10 metric):

| policy, metric | m=10 | m=20 | m=50 |
|---|---|---|---|
| FIFO AF | 10.14 | 8.001 | 3.664 |
| FIFO AS | 720.3 | 755.7 | 689.9 |
| SEPT AF | 1.563 | 1.328 | 1.136 |
| SEPT AS | 20.44 | 14.98 | 9.31 |
| SPT AF | 0.9283 | 0.8513 | 0.9152 |
| SPT AS | 10.86 | 5.982 | 3.259 |
| SERPT AF | 0.7211 | 0.7798 | 0.8814 |
| SERPT AS | 0.2307 | 0.3775 | 0.5841 |
| SRPT AF | 0.6406 | 0.6989 | 0.854 |
| SRPT AS | 0.1871 | 0.3538 | 0.5562 |
