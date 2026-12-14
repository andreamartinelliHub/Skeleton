# Progetto

> **Per chi:** chi valuta · **Risponde a:** quale problema risolve, con quali requisiti, come è costruita la soluzione? · **Non contiene:** il registro delle decisioni (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), i termini (→ [GLOSSARIO](GLOSSARIO.md)), gli esiti (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Il caso d'uso

- **Problema:** chi lavora con i dati salva e scambia tabelle in formati diversi senza sapere quanto pesano, quanto costano e quando conviene l'uno o l'altro.
- **Chi lo usa:** chi deve scegliere un formato per salvare, scambiare o consegnare dati; chi legge il report per decidere.
- **Scenario:** si lancia la pipeline; le misure si fanno una volta e restano in cache; il report HTML si apre e si consegna. Se cambia il testo, si rigenera solo il report.
- **Domande a cui risponde:**
  1. perché esistono tanti formati?
  2. quanto pesa la stessa tabella in ognuno?
  3. quanto aiuta lo zip?
  4. conviene la RAM o il disco?

## 2. Requisiti

| # | requisito | criterio di accettazione | verifica |
|---|---|---|---|
| R1 | la pipeline gira subito dopo l'installazione | `uv run python pipeline.py` senza modifiche, in meno di 2 minuti | [V1](3_VALIDAZIONE.md#v1) |
| R2 | il report si consegna da solo | un file HTML con le figure dentro, che si apre senza altri file | [V2](3_VALIDAZIONE.md#v2) |
| R3 | nessun numero scritto a mano nel report | ogni `{{nome}}` viene da `out/facts.json`; se ne manca uno, il report non si genera | [V2](3_VALIDAZIONE.md#v2) |
| R4 | le misure non si rifanno a ogni esecuzione | con la cache, la pipeline dura meno di 10 s | [V3](3_VALIDAZIONE.md#v3) |
| R5 | tempo e spazio di ogni step sono registrati | una riga per step in `out/steps.jsonl`, con `status: ok` | [V4](3_VALIDAZIONE.md#v4) |
| R6 | il report risponde alle quattro domande | una sezione per domanda, con figura e conclusione | [V5](3_VALIDAZIONE.md#v5) |

## 3. Il sistema

```
src/*.py (funzioni) → notebooks/0x_*.ipynb (flusso) → out/fig, out/facts.json → reports/0x.md (testo) → out/0x_*.html
```

Tempo e spazio dalla prova di riferimento ([VALIDAZIONE §3](3_VALIDAZIONE.md#3-prestazioni)); lo spazio è la memoria di picco sopra quella di partenza, notebook compreso.

| step | input | output | tempo | spazio |
|---|---|---|---|---|
| 01_file_formats | tabella sintetica | notebook eseguito, figure, numeri, report | 50,3 s (4,9 s con la cache) | 563 MB |
| ↳ measures | tabella da 50.000 righe | `data/measures_50000.parquet` | 44,6 s (0,02 s con la cache) | 299 MB |

**Regole del flusso**
- Il codice sta in `src/`: nel notebook una riga per chiamata.
- Ogni sezione segue la forma domanda → scelta → risultato → figura.
- I numeri del report vengono da `out/facts.json`, mai ricopiati a mano.
- Il report si scrive in `.md` e diventa `.html`: il `.md` si legge su GitHub, l'`.html` si consegna.

## 4. Struttura della consegna

| file o cartella | ruolo |
|---|---|
| `README.md`, `README.html` | ingresso: avvio rapido, cosa si può fare, come è fatto; l'html è lo stesso testo da leggere nel browser |
| `example.html` | il toy-example spiegato, con i risultati di un'esecuzione vera; si riscrive o si toglie con l'esempio |
| `pipeline.py` | la pipeline: i notebook in ordine, ognuno con tempo e spazio |
| `src/common.py` | cartelle, figure, numeri per il report, stile |
| `src/formats.py` | il tema dell'esempio: formati, misure |
| `src/nb01.py` | tutto ciò che chiama il notebook 01 |
| `src/report.py` | da `reports/0x.md` a `out/0x_*.html` |
| `src/track.py` | tempo e spazio di ogni step |
| `notebooks/` | il flusso dell'analisi |
| `reports/` | il testo dei report |
| `out/` | gli output (fuori da git) |
| `data/` | la cache (fuori da git) |
| `pyproject.toml`, `uv.lock` | dipendenze; `uv.lock` nasce al primo `uv sync` |
| `DOC/` | la documentazione |

## 5. Scelte di fondo

- [P1](0_DEV_ROADMAP.md#p1): una tabella aziendale tipica, misurata nel caso migliore.
- [S1](0_DEV_ROADMAP.md#s1): funzioni in `src/`, flusso nei notebook, testo in `reports/`.
- [S2](0_DEV_ROADMAP.md#s2): i numeri del report vengono solo da `facts.json`.
