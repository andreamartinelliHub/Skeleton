# Roadmap per chi sviluppa

> **Per chi:** chi mantiene o sviluppa · **Risponde a:** da dove viene, dove è, dove va, perché è fatto così? · **Non contiene:** istruzioni d'uso (→ [MANUALE](1_MANUALE.md)), esiti delle verifiche (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Stato

Versione **v0.1.0** del **__DATE__**, generata da Skeleton __SKELETON_VERSION__.

| componente | stato | nota |
|---|---|---|
| pipeline | fatto | i notebook in ordine, ognuno misurato |
| notebook 01, formati di file | fatto | quattro domande, tre figure |
| misure | fatto | 7 formati, peso, zip, tempi in RAM e su disco; cache in `data/` |
| report | fatto | da `reports/01.md` a un HTML unico, numeri da `facts.json` |
| tempo e spazio | fatto | `track.py`, una riga JSON per step |
| test automatici | da fare | oggi la verifica è la pipeline che arriva in fondo |
| dati veri | da fare | la tabella è sintetica |

## 2. Prossimi passi

| priorità | cosa | perché | dipende da | decisione |
|---|---|---|---|---|
| 1 | sostituire l'esempio con l'analisi vera: un notebook `02_…` per la prima domanda del cliente | l'esempio serve a partire, non è il prodotto | — | [S1](#s1) |
| 2 | dati veri in `data/`, con data dictionary e checksum | i numeri di un report si difendono solo se si sa da dove vengono | 1 | [P1](#p1) |
| 3 | un test per ogni funzione di `src/` che produce un numero del report | oggi un errore si vede solo leggendo il report | 1 | [S2](#s2) |
| 4 | primo tag `v0.1` alla prima consegna | ogni consegna è un tag | 1 | — |

## 3. Decisioni di fondo

P = problema (dati, dominio) · S = soluzione (codice, struttura, strumenti).

| # | decisione | stato |
|---|---|---|
| [P1](#p1) | una tabella aziendale tipica, misurata nel caso migliore | valida |
| [S1](#s1) | funzioni in `src/`, flusso nei notebook, testo in `reports/` | valida |
| [S2](#s2) | i numeri del report vengono solo da `facts.json` | valida |
| S3 | le misure stanno in cache in `data/`, una per numero di righe | valida |
| S4 | tempo e spazio di ogni notebook in `out/steps.jsonl` | valida |

<a id="p1"></a>
### P1 · Una tabella aziendale tipica, misurata nel caso migliore · __DATE__ · valida
- **Ipotesi:** i dati che si salvano più spesso sono tabelle con un id, una data, una categoria, numeri e poco testo. I tempi su un computer condiviso oscillano.
- **Tesi:** una tabella sintetica di 50.000 righe con queste colonne, la stessa per tutti i formati; ogni tempo è il più breve di 3 ripetizioni.
- **Dimostrazione:** `src/formats.py` (`table`, `_best`); [VALIDAZIONE V5](3_VALIDAZIONE.md#v5).
- **Conseguenze:** i risultati valgono per tabelle simili. Con molto testo o molti null i rapporti cambiano: va rifatta con i dati del cliente.

<a id="s1"></a>
### S1 · Funzioni in `src/`, flusso nei notebook, testo in `reports/` · __DATE__ · valida
- **Ipotesi:** i notebook sono comodi per esplorare ma difficili da rivedere e da riusare; un report scritto dentro un notebook si consegna male.
- **Tesi:** la logica sta in funzioni `.py` (una per domanda, in `src/nb0x.py`); il notebook chiama una funzione per cella e mostra il risultato; il testo sta in `reports/0x.md` e diventa HTML.
- **Dimostrazione:** `notebooks/01_file_formats.ipynb`: 7 celle di codice da una a tre righe, che chiamano `src/nb01.py`.
- **Conseguenze:** le funzioni si possono testare e rivedere in git; il notebook si riesegue senza toccarlo; il testo si corregge senza rieseguire nulla.

<a id="s2"></a>
### S2 · I numeri del report vengono solo da `facts.json` · __DATE__ · valida
- **Ipotesi:** un numero ricopiato a mano resta vecchio quando i dati cambiano.
- **Tesi:** le funzioni salvano ogni numero citato con `fact("nome", valore)`; il report lo cita come `{{nome}}`; se ne manca uno, `report.py` si ferma con l'elenco dei mancanti.
- **Dimostrazione:** `src/report.py`, `build`; [VALIDAZIONE V2](3_VALIDAZIONE.md#v2).
- **Conseguenze:** cambiare i dati e rilanciare aggiorna tutto il report. Ogni numero nuovo nel testo richiede un `fact()`.

## 4. Punti fragili

| punto | rischio | segnale | cosa fare |
|---|---|---|---|
| cache delle misure | la chiave è solo il numero di righe: se cambia `formats.py`, la cache resta vecchia | i numeri non cambiano dopo una modifica | cancellare `data/` |
| notebook salvati con i risultati | ogni esecuzione li modifica: diff lunghi in git | `git status` mostra i notebook | committarli con il codice che li ha prodotti |
| `facts.json` si accumula | un numero tolto dal notebook resta nel file | numeri vecchi in `facts.json` | cancellare `out/` prima di una consegna |
| versioni delle dipendenze | `pyproject.toml` usa solo `>=`: pandas o matplotlib possono cambiare output | figure o numeri diversi dopo `uv lock --upgrade` | tenere `uv.lock` su git |
| report rigenerato da solo | `report.py` usa figure e numeri dell'ultima esecuzione: dopo una modifica al codice sono vecchi | il report non riflette la modifica | dopo ogni modifica a `src/` o ai notebook, rilanciare `pipeline.py` |

## 5. Come si sviluppa

1. **Decisione:** un blocco in §3 prima del codice, se cambia un'ipotesi o una scelta.
2. **Codice:** una domanda nuova è una funzione in `src/nb0x.py`; un notebook nuovo è `notebooks/0x_nome.ipynb`, con il suo nome in `STEPS` di `pipeline.py`; il testo è `reports/0x.md`.
3. **Pipeline:** `uv run python pipeline.py`; il log di tempo e spazio è `out/steps.jsonl`.
4. **Verifica:** la pipeline arriva in fondo; i numeri del report sono plausibili; il report si apre.
5. **Commit e push:** secondo la strategia git qui sotto.
6. **Rilascio:** il tag, una riga in §6, [MANUALE §10](1_MANUALE.md#10-versione); il report HTML si consegna.

### Strategia git

- **Un ramo, `main`.** Il lavoro è lineare e lo segue una persona: niente rami lunghi da riallineare.
- **Un commit per punto chiuso.** Non si accumulano giorni di modifiche non salvate.
- **Messaggi di una riga, in italiano:** `[ADD]: …` qualcosa di nuovo, `[MOD]: …` una modifica, `[DEL]: …` qualcosa che si toglie. Presente, terza persona, maiuscola iniziale (es. `[MOD]: Riscrive la sezione 2 del report`). Nessun corpo, nessun trailer.
- **Push quando un punto è concluso**, non a metà.
- **Mai su git:** dati grezzi, cache, segreti (`.env`), output che si rigenerano. Stanno nel `.gitignore`.
- **Tag per le consegne:** `vX.Y` su ogni versione consegnata, con una riga in §6.

## 6. Storia

| versione | data | cosa cambia | decisioni |
|---|---|---|---|
| v0.1.0 | __DATE__ | esempio di partenza generato da Skeleton __SKELETON_VERSION__ | P1, S1, S2 |

**Decisioni superate**

Nessuna, per ora.
