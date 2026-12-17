# Stima energia e CO2e (generata da scripts/energy_estimate.py)

Formula Green Algorithms: E = t (n_c P_c u_c + n_m P_m) PUE. P_c = 28 W / 8 core = 3.50 W per core-s di CPU (user+sys), u_c = 1, P_m = 0.3725 W/GB su 1.6 GB x tempo di orologio, PUE = 1. CI 2024: Svezia 34.91, Italia 281.4, mondo 471.08 gCO2e/kWh.

| livello | strato | core-s | wall s | quota motore C++ | kWh | g CO2e (SE) | g CO2e (IT) | metodo |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 19-21 nov (7 pct) | preprocessing dati (trace Azure) (*) | 300 | 300 | 0% | 0.00034 | 0.012 | 0.096 | IPOTESI 300 s x 1 core (nessun time; data.log senza tempi) |
| 19-21 nov (7 pct) | calibrazione (trace 2021) (*) | 300 | 300 | 0% | 0.00034 | 0.012 | 0.096 | IPOTESI 300 s x 1 core (calibration.log vuoto) |
| 19-21 nov (7 pct) | test V0-V3 ridotti (all_tests, rr_fuzz, v3_ks) | 383 | 135 | 0% | 0.00039 | 0.014 | 0.111 | user+sys da .time |
| 19-21 nov (7 pct) | test pytest v3.6 (142 test) (*) | 332 | 83 | 0% | 0.00034 | 0.012 | 0.095 | wall 82,9 s x 4 processi (ipotesi, nessun time) |
| 19-21 nov (7 pct) | V3_FULL (1000 repliche) (*) | 817 | 204 | 0% | 0.00083 | 0.029 | 0.233 | wall 204 s x 4 processi (ipotesi, DECISIONS/REPORT) |
| 19-21 nov (7 pct) | V2 (240 run) | 41 | 12 | 70% | 0.00004 | 0.001 | 0.012 | user+sys da v2_time.log |
| 19-21 nov (7 pct) | pilota + prova di fumo pilota | 59 | 17 | 75% | 0.00006 | 0.002 | 0.017 | user+sys (.time e GNU time) |
| 19-21 nov (7 pct) | Tier 0 | 587 | 154 | 89% | 0.00060 | 0.021 | 0.168 | user+sys (GNU time) |
| 19-21 nov (7 pct) | Tier 0 replica (*) | 485 | 127 | 88% | 0.00049 | 0.017 | 0.139 | wall 127 s (log) x utilizzo 3.82 misurato in Tier 0 (ipotesi) |
| 19-21 nov (7 pct) | Tier 1 | 132 | 34 | 77% | 0.00013 | 0.005 | 0.038 | user+sys (GNU time) |
| 19-21 nov (7 pct) | Tier 2 | 170 | 45 | 76% | 0.00017 | 0.006 | 0.049 | user+sys (GNU time) |
| 19-21 nov (7 pct) | Tier 3 | 323 | 84 | 85% | 0.00033 | 0.011 | 0.092 | user+sys (GNU time) |
| 19-21 nov (7 pct) | Tier 1b (*) | 69 | 18 | 76% | 0.00007 | 0.002 | 0.020 | wall 18 s (log) x utilizzo 3.82 (ipotesi) |
| 24 nov (6 pct, rerun) | ricalibrazione (trace 2021, modello 6 pct) (*) | 106 | 106 | 0% | 0.00012 | 0.004 | 0.034 | wall 106 s da cal.start/end x 1 core (IPOTESI 1 core); il controllo legacy non e' cronometrato (non contato) |
| 24 nov (6 pct, rerun) | pilota + delta (24/11) (*) | 73 | 19 | 19% | 0.00007 | 0.003 | 0.021 | wall 19 s da pilot.start/end x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | V2 (240 run, 24/11) (*) | 23 | 6 | 56% | 0.00002 | 0.001 | 0.007 | wall 6 s (timings.txt) x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | Tier 0 (24/11) (*) | 176 | 46 | 80% | 0.00018 | 0.006 | 0.050 | wall 46 s (timings.txt) x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | Tier 0 replica (24/11) (*) | 180 | 47 | 78% | 0.00018 | 0.006 | 0.051 | wall 47 s x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | Tier 1 (24/11) (*) | 65 | 17 | 69% | 0.00007 | 0.002 | 0.019 | wall 17 s x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | Tier 1b (24/11) (*) | 27 | 7 | 66% | 0.00003 | 0.001 | 0.008 | wall 7 s x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | Tier 1b' (40 istanze, 1440 run) (24/11) (*) | 134 | 35 | 68% | 0.00014 | 0.005 | 0.038 | wall 35 s x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | Tier 2 (24/11) (*) | 99 | 26 | 64% | 0.00010 | 0.004 | 0.028 | wall 26 s x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | Tier 3 (24/11) (*) | 191 | 50 | 81% | 0.00019 | 0.007 | 0.055 | wall 50 s x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 24 nov (6 pct, rerun) | estrazioni e valutazioni (data_log, *_eval, report_values, report_extra, figura) (*) | 27 | 27 | 0% | 0.00003 | 0.001 | 0.009 | somma wall 27 s di 11 passi (timings.txt, report_extra e figura contati due volte) x 1 core (IPOTESI 1 core) |
| 24 nov (6 pct, rerun) | test pytest 24/11 (165 test x2 + 4 file) (*) | 671 | 168 | 0% | 0.00068 | 0.024 | 0.191 | wall 168 s (log pytest) x 4 processi (IPOTESI, come la riga del 19/11) |
| 24 nov (6 pct, rerun) | test di sensibilita' FIFO (fifo_test, 3 varianti, alpha vecchio) (*) | 257 | 67 | 0% | 0.00026 | 0.009 | 0.074 | runtime_s di result.json (67 s) x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 19-21 nov (7 pct) | Tier 1b' 21/11 (modello 7 pct; omesso il 19/11) (*) | 256 | 67 | 71% | 0.00026 | 0.009 | 0.073 | wall 67 s (DECISIONS 44) x utilizzo 3.82 del Tier 0 del 19/11 (IPOTESI: nessun GNU time nel rerun) |
| 25 nov (verifiche) | fifo_test a alpha nuovo (4 varianti, 25/11) | 405 | 111 | 0% | 0.00041 | 0.014 | 0.116 | user+sys (GNU time, out/fifo_test_alpha_new/*.time) |
| 25 nov (verifiche) | riesecuzione fuzz + pytest completo x2 (25/11) (*) | 481 | 182 | 0% | 0.00050 | 0.017 | 0.140 | IPOTESI: stessi user+sys misurati il 19/11 (rr_fuzz.time, all_tests.time); pytest 2 volte (una per la correzione di test_tier1c) |
| | **TOTALE** | 7169 | | 34% | 0.00738 | 0.258 | 2.078 | |

## Totali per livello (scenario base)

| livello | core-ore | kWh | g CO2e SE | g CO2e IT |
|---|---:|---:|---:|---:|
| 19-21 nov (7 pct) | 1.18 | 0.00440 | 0.154 | 1.238 |
| 24 nov (6 pct, rerun) | 0.56 | 0.00207 | 0.072 | 0.584 |
| 25 nov (verifiche) | 0.25 | 0.00091 | 0.032 | 0.256 |

Livello 19-21 nov = lavoro realmente speso con il modello a 7 percentili (righe congelate da out/archive_7pct/energy/energy_estimate.json, piu' Tier 1b' del 21/11 omesso allora). Livello 24 nov = rerun completo con il modello paper-faithful (tempi da out/rerun_p6/timings.txt). Livello 25 nov = verifiche e sensibilita' a alpha nuovo. Il totale somma tutti i livelli.

(*) strato senza misura diretta (ipotesi nella colonna metodo).
Quota di core-s misurata direttamente: 29%.

## Scenari

| scenario | core-ore | kWh | g CO2e SE | g CO2e IT | g CO2e mondo |
|---|---:|---:|---:|---:|---:|
| base | 1.99 | 0.0074 | 0.26 | 2.08 | 3.48 |
| alto (cTDP 54 W, RAM 6 GB) | 1.99 | 0.0150 | 0.52 | 4.22 | 7.06 |
| motore Python (rapporto misurato) | 23.31 | 0.0853 | 2.98 | 24.01 | 40.19 |
| motore Python (Pereira energia) | 39.76 | 0.1455 | 5.08 | 40.93 | 68.52 |
| motore Python (Pereira tempo) | 32.60 | 0.1193 | 4.16 | 33.57 | 56.20 |

Rapporto Python/C++ usato per il motore: 32.3963 (out/energy/py_vs_cpp.json (chiave ratio_of_sums_sim)). Letteratura (Pereira et al. 2021, Tab. 4, normalizzato a C): energia 56.6 (75,88/1,34), tempo 46.1 (71,90/1,56). Lo scenario Python moltiplica solo i core-s del motore (cpu_s dei summary.csv) e aggiunge il tempo di orologio corrispondente (core-s / utilizzo medio).
