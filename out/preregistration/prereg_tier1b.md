# Preregistrazione Tier 1b (esplorativo) - RQ-a
Data e ora di scrittura: 2026-11-19T16:55:32+01:00 (prima di qualsiasi simulazione del Tier 1b). Etichetta: ESPLORATIVO, preregistrato.
Domanda: le curve di A1 e A3 collassano a parita' di c2hat misurato al nodo?

## Disegno
- Istanze 1..20, livelli L in {alpha* = 0,288 ; alpha_med = 1,135} (freeze). Run: A1 con alpha_A1(i, L), chi=0,9, m=20, seed (1,2), POL6, tier "T1b", label A1b_star / A1b_med. Confronto con i run A3_star / A3_med gia' esistenti (Tier 0).
- Bersaglio: media sui seed di `arr_c2hat_ratio_all` dei run A3_L dell'istanza i. Motivo: e' la colonna con cui la previsione E[c2hat_A1] e' stata verificata (pred_check, rapporto 1,00 +- 1%) e usata in analysis.collapse_A1_A3; e' un rapporto di somme sui minuti con N>=2, meno rumoroso della media per minuto (`arr_c2hat_mean`).
- alpha_A1(i, L): da E[c2hat_A1] = c2 H_cnt N/(N-1), c2_A1 = bersaglio / (H_cnt N/(N-1)), alpha = alpha_from_c2(c2_A1). H_cnt e N = medie dei run A1 esistenti (Tier 0 e Tier 1) dell'istanza i (identici fra livelli: i conteggi sono gli stessi). Calcolati SOLO da dati Tier 0/1, non dai risultati di R (funzione faasburst.run.tier1b_alphas).
- Esclusione per (i, L): c2_A1 >= K-1 = 59 (alpha <= 0), oppure alpha < 0,01 (limite del generatore: Dirichlet quasi degenere). Escluse: alpha*: 10/20; alpha_med: 0/20.
- Un livello e' VALUTABILE solo con almeno 10 istanze valide; altrimenti i numeri sono riportati ma il livello e' fuori dalla regola di lettura.

## Test principale (appaiato per istanza, senza bin)
Per ogni combinazione k in (SEPT/FIFO, SERPT/RR-10) x (AF, AS) e per ogni L: Delta_i = log R_i(A1b_L) - log R_i(A3_L), media sui seed, solo istanze valide per L. Collasso se |mean Delta| < delta_k (delta_per_combo del freeze: 0,075 / 0,185 / 0,034 / 0,304 per SEPT-FIFO AF, SEPT-FIFO AS, SERPT-RR AF, SERPT-RR AS; valori esatti letti da DESIGN_FREEZE.json). Riportati: mean Delta, delta_k, IC95 bootstrap percentile (10000 ricampionamenti delle istanze, seed 0). L'IC e' descrittivo, il criterio e' sul punto.
Verifica di manipolazione: per istanza, rapporto c2hat realizzato (arr_c2hat_ratio_all, media sui seed) A1b / A3 allo stesso L; mediana e IQR. Si attende ~1 (il rumore dei run e' ~ pochi %).

## Regola di lettura (scritta prima)
Sui livelli valutabili, con tutte le combinazioni x livelli: tutte collassano -> "c2hat al nodo sufficiente (esplorativo)"; nessuna collassa -> "non sufficiente"; altrimenti "dipende dalla politica", indicando le combinazioni che collassano e quelle no. Se la manipolazione fallisce (mediana del rapporto fuori da [0,9; 1,1]) l'esito e' "non interpretabile".
Nessun altro uso dei risultati per modificare il disegno.

## alpha_A1 preregistrati (da dati esistenti)
### alpha*
| i | bersaglio c2hat A3 | H_cnt | N | c2_A1 | alpha_A1 |
|--|--|--|--|--|--|
| 1 | 3.457 | 0.091 | 4172 | 38.02 | ESCLUSA |
| 2 | 3.437 | 0.053 | 3455 | 64.29 | ESCLUSA |
| 3 | 3.418 | 0.809 | 17788 | 4.23 | 0.2160 |
| 4 | 3.423 | 0.078 | 4426 | 43.82 | ESCLUSA |
| 5 | 3.413 | 0.062 | 1824 | 55.18 | ESCLUSA |
| 6 | 3.417 | 0.093 | 3863 | 36.79 | 0.0101 |
| 7 | 3.441 | 0.110 | 3731 | 31.22 | 0.0148 |
| 8 | 3.463 | 0.051 | 3862 | 68.04 | ESCLUSA |
| 9 | 3.394 | 0.139 | 3570 | 24.44 | 0.0236 |
| 10 | 3.406 | 0.137 | 4176 | 24.84 | 0.0229 |
| 11 | 3.408 | 0.107 | 4532 | 31.99 | 0.0141 |
| 12 | 3.404 | 0.095 | 2582 | 35.63 | 0.0109 |
| 13 | 3.406 | 0.066 | 4023 | 51.60 | ESCLUSA |
| 14 | 3.393 | 0.691 | 11425 | 4.91 | 0.1835 |
| 15 | 3.442 | 0.087 | 3290 | 39.37 | ESCLUSA |
| 16 | 3.466 | 0.079 | 3454 | 43.90 | ESCLUSA |
| 17 | 3.415 | 0.147 | 2033 | 23.23 | 0.0257 |
| 18 | 3.406 | 0.076 | 1642 | 45.05 | ESCLUSA |
| 19 | 3.420 | 0.080 | 3048 | 42.71 | ESCLUSA |
| 20 | 3.429 | 0.694 | 8513 | 4.94 | 0.1823 |
### alpha_med
| i | bersaglio c2hat A3 | H_cnt | N | c2_A1 | alpha_A1 |
|--|--|--|--|--|--|
| 1 | 0.830 | 0.091 | 4172 | 9.13 | 0.0911 |
| 2 | 0.819 | 0.053 | 3455 | 15.32 | 0.0475 |
| 3 | 0.828 | 0.809 | 17788 | 1.02 | 0.9433 |
| 4 | 0.822 | 0.078 | 4426 | 10.52 | 0.0768 |
| 5 | 0.819 | 0.062 | 1824 | 13.24 | 0.0576 |
| 6 | 0.821 | 0.093 | 3863 | 8.84 | 0.0946 |
| 7 | 0.825 | 0.110 | 3731 | 7.49 | 0.1147 |
| 8 | 0.822 | 0.051 | 3862 | 16.16 | 0.0442 |
| 9 | 0.825 | 0.139 | 3570 | 5.94 | 0.1488 |
| 10 | 0.826 | 0.137 | 4176 | 6.03 | 0.1464 |
| 11 | 0.821 | 0.107 | 4532 | 7.70 | 0.1110 |
| 12 | 0.806 | 0.095 | 2582 | 8.44 | 0.0998 |
| 13 | 0.824 | 0.066 | 4023 | 12.48 | 0.0621 |
| 14 | 0.823 | 0.691 | 11425 | 1.19 | 0.8087 |
| 15 | 0.832 | 0.087 | 3290 | 9.52 | 0.0867 |
| 16 | 0.822 | 0.079 | 3454 | 10.41 | 0.0778 |
| 17 | 0.827 | 0.147 | 2033 | 5.62 | 0.1582 |
| 18 | 0.828 | 0.076 | 1642 | 10.94 | 0.0732 |
| 19 | 0.815 | 0.080 | 3048 | 10.18 | 0.0799 |
| 20 | 0.824 | 0.694 | 8513 | 1.19 | 0.8116 |
