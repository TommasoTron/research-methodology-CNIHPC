# Preregistrazione Tier 1b' (confermativo per H2b) - RQ2
Data e ora di scrittura: 2026-11-21T19:35:00+01:00 (prima di qualsiasi simulazione sulle istanze 3001-3040). Etichetta: CONFERMATIVO per H2b (SEPT/FIFO), equivalenza per SERPT/RR-10. Disegno: out/reviews/proposta_RQ2_RQ3.md, sezione 2B.
Dopo l'hash (prereg_tier1b_prime.sha256) questo file NON si modifica: le correzioni vanno in un file di emendamento separato e datato (out/reviews/prereg_tier1b_prime_emendamento_<data>.md).

## Dichiarazione su origine e forma del test
- H2b (a parita' di c2hat al nodo, i burst di una sola funzione riducono il vantaggio di SEPT piu' dei burst condivisi; effetto atteso minore per SERPT, che e' preemptive e condiziona sul tempo gia' trascorso) era scritta nel research plan del 1/10, prima di qualsiasi dato.
- La FORMA del test (abbinamento inverso, test unilaterale Delta > +delta_k per SEPT/FIFO, TOST per SERPT/RR-10, Holm sulle 4 combinazioni) e' stata scelta DOPO aver visto i risultati del Tier 1b (esplorativo, istanze 1-20, seed 1-2). Il Tier 1b mostrava, per SEPT/FIFO, Delta positivi (circa +0,22 e +0,43 a alpha*) e, per SERPT/RR-10 AF a livello med, circa +0,007. I dati di questo Tier 1b' (istanze e seed) sono nuovi e non sono stati osservati.

## Domanda
A parita' di c2hat misurato al nodo, A1 (burst per funzione) perde piu' vantaggio di A3 (burst condiviso, un solo flusso)? Il livello di c2hat e' quello di A1 ad alpha*, e A3 viene portato a quel livello (abbinamento inverso), invece di spingere A1 verso alpha < 0,01 come nel Tier 1b.

## Disegno
- Istanze: 3001..3040 (40 istanze, mai usate: i Tier usano 1-20, 1001-1005, 2001-2020). Verificato in out/logs/tier1b_prime_unused_check.log che nessuna istanza 3001-3040 compare in alcun summary.csv in out/.
- Seed: 21 e 22. DEVIAZIONE dalla proposta (che indicava 5-6): i seed 5 e 6 risultano gia' usati, perche' out/v2/summary.csv contiene seed 1..20 (nel V2 il seed coincide con l'indice dell'istanza), quindi anche 11 e 12 sono usati. I seed 1-4 sono usati dai Tier 0-3 e dalla replica; 1 dal pilota. I seed 21 e 22 non compaiono in nessun summary.csv (stesso log di verifica).
- Parametri comuni al Tier 1b: chi = 0,9, m = 20, T = 30 min (la finestra di build_chain), 6 politiche POL6 = FIFO, SEPT, SPT, RR-10, SERPT, SRPT. Etichetta tier "T1c" nei summary.
- Condizioni, per istanza e per seed:
  - A0: baseline per D (generatore A0, label "A0", come nel Tier 0/1b).
  - A1c_star: A1 con alpha = alpha* = 0,28782109684401114 (DESIGN_FREEZE.json, invariato).
  - A3c_match: A3 con alpha_A3(i) calcolato per istanza (sotto).
  - A3 ad alpha* NON e' incluso: nel Tier 1b A3_star serviva da comparatore a un c2hat diverso; nell'abbinamento inverso il comparatore di A1 e' A3c_match, quindi A3 a alpha* non e' usato per questo confronto. (Scelta dichiarata.)
- Numero di run: 40 x 2 x 3 x 6 = 1440.

## Metodo di abbinamento (inverso, per istanza)
1. Fase 1: si eseguono A0 e A1c_star su tutte le istanze e seed.
2. Bersaglio: c2hat_target(i) = media sui seed 21 e 22 di `arr_c2hat_ratio_all` dei run A1c_star dell'istanza i (stessa colonna del Tier 1b e di pred_check). Si usa SOLO questa statistica di arrivi, mai metriche delle politiche.
3. alpha_A3(i) = alpha_from_c2(c2hat_target(i)) = ((K-1)/c2hat_target - 1)/K con K = 60 (faasburst.arrivals.alpha_from_c2). Nessuna correzione per il bias del generatore: il controllo della manipolazione (sotto) lo verifica.
4. Esclusione a priori dell'istanza se c2hat_target >= K-1 = 59 (alpha <= 0) o alpha_A3 < 0,01 (limite del generatore, come nel Tier 1b).
5. Fase 2: si eseguono A3c_match con alpha_A3(i), stessi seed 21 e 22, stesse politiche. I bersagli e gli alpha sono scritti in out/tier1c/alphas.json prima della fase 2 e non vengono ricalcolati.

## Controllo della manipolazione (regola fissata qui)
Per istanza i: rho_i = media sui seed di `arr_c2hat_ratio_all` di A3c_match / media sui seed di `arr_c2hat_ratio_all` di A1c_star. L'istanza e' VALIDA solo se rho_i e' in [0,9; 1,1]. Le istanze con rho_i fuori range sono ESCLUSE dal test e riportate una per una (con rho_i e Delta_i). Il livello e' VALUTABILE solo con almeno 30 istanze valide su 40; altrimenti i numeri sono riportati ma l'esito e' "non valutabile" e nessuna conclusione e' tratta. In ogni caso si riportano mediana, quartili, minimo e massimo di rho_i su tutte le istanze.

## Statistiche
- Delta_i(k) = media sui seed di [log R_i(A1c_star) - log R_i(A3c_match)], con R = metrica(prima politica)/metrica(seconda), k in {SEPT/FIFO, SERPT/RR-10} x {AF, AS}. Stessa definizione e stesso segno del Tier 1b (faasburst.analysis.D_i con cond_level = A1c_star, cond_base = A3c_match): Delta > 0 significa che A1 perde piu' vantaggio della politica data-driven di A3. Solo istanze valide.
- delta_k dal freeze (DESIGN_FREEZE.json, delta_per_combo, valori esatti letti dal file e invariati): SEPT/FIFO AF 0,07484; SEPT/FIFO AS 0,18464; SERPT/RR-10 AF 0,03355; SERPT/RR-10 AS 0,30395.
- Sia xbar la media di Delta_i, s la deviazione standard (ddof=1), n il numero di istanze valide, t con n-1 gradi di liberta'.
- H2b (SEPT/FIFO, AF e AS). H0: mu <= delta_k; H1: mu > delta_k. Statistica t = (xbar - delta_k)/(s/sqrt(n)); p grezzo = P(T >= t) unilaterale.
- Equivalenza (SERPT/RR-10, AF e AS), TOST. H0: |mu| >= delta_k. p_basso = P(T >= (xbar + delta_k)/(s/sqrt(n))), p_alto = P(T <= (xbar - delta_k)/(s/sqrt(n))); p TOST = max(p_basso, p_alto). Si riporta anche l'IC 90% (t) di mu.
- Correzione di Holm sui 4 p grezzi (2 unilaterali + 2 TOST), alpha familiare = 0,05. Si riportano p grezzi e p aggiustati.
- Descrittivi (non entrano nella decisione): IC95 bootstrap percentile della media (10000 ricampionamenti delle istanze, generatore con seed 0), D_i(A1c_star vs A0) e D_i(A3c_match vs A0) medi (log R(cond) - log R(A0)), n valide.

## Regola di decisione (scritta prima)
- Per SEPT/FIFO e per ciascuna metrica: "H2b confermata" se il p aggiustato di Holm < 0,05; altrimenti "H2b non confermata" (non significa assenza di effetto).
- H2b nel suo complesso (SEPT/FIFO): confermata se lo e' per AF e AS; "confermata in parte" se per una sola metrica; "non confermata" altrimenti.
- Per SERPT/RR-10 e per ciascuna metrica: "equivalenza dimostrata entro +-delta_k" se il p TOST aggiustato di Holm < 0,05; altrimenti "equivalenza non dimostrata" (si evita il termine "collasso"). Il contrasto fra le due politiche e' letto solo se la manipolazione e' valida e il livello valutabile.
- Nessun'altra regola, soglia o analisi modifica questa decisione.

## Esclusioni e deviazioni
- Esclusioni ammesse: solo (a) istanze con alpha_A3 non ammesso (passo 4), (b) istanze con rho_i fuori [0,9; 1,1], (c) istanze in cui una metrica dell'analisi non sia finita e positiva (R non definito), riportate con il motivo. Nessuna esclusione in base ai risultati delle politiche.
- Qualsiasi deviazione dal protocollo (run falliti, istanze rigenerate, bug) va in un emendamento datato prima di guardare i risultati delle politiche; l'esito e' comunque riportato.

## Si riporta in ogni caso
Tutti i 4 test con p grezzo e aggiustato, xbar, s, n, delta_k, IC90 (TOST) e IC95 bootstrap; l'elenco completo delle istanze con c2hat_target, alpha_A3, rho_i, valida/esclusa e motivo; mediana, quartili, minimo e massimo di rho_i; i risultati sensibilita' su TUTTE le 40 istanze (ignorando il controllo rho_i, solo descrittivo); D medi rispetto ad A0; il tempo di calcolo; l'esito anche se il livello non e' valutabile o se H2b non e' confermata.

## Implementazione
`faasburst.run --tier1c --freeze DESIGN_FREEZE.json` (out/tier1c, fasi 1 e 2 in sequenza, alpha in out/tier1c/alphas.json); valutazione `scripts/tier1b_prime_eval.py` -> out/tier1c/eval.json; test in tests/test_tier1c.py. Il run si avvia solo dopo il via libera esplicito.
