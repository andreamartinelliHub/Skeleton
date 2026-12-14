# Manuale

> **Per chi:** chi usa · **Risponde a:** a cosa serve, come si installa, si usa e si mantiene? · **Non contiene:** perché è fatto così (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), come è stato verificato (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. A cosa serve

- **Cosa fa:** scrive la stessa tabella in 7 formati (CSV, JSON, XLSX, SQLite, pickle, Parquet, Feather), misura peso, effetto dello zip e tempi di scrittura e lettura in RAM e su disco, e ne fa un report HTML da consegnare.
- **Per chi:** chi prepara analisi di dati per un cliente e vuole partire da una pipeline che va dai dati al report senza passaggi a mano.
- **Cosa non fa:** non usa dati veri: la tabella è sintetica; non confronta formati per dati non tabellari (immagini, testo libero).

## 2. Cosa ti serve

| cosa | dettaglio |
|---|---|
| sistema | Linux o macOS; [uv](https://docs.astral.sh/uv/), che porta Python 3.12 se manca |
| dati | nessuno: la tabella da 50.000 righe si genera da sola |
| accessi | nessuno |
| spazio su disco | circa 0,6 GB per `.venv/`; meno di 1 MB per `out/` e `data/` |
| tempo | installazione: meno di un minuto; prima esecuzione: circa 50 s; le successive, con la cache: circa 6 s |

## 3. Installazione

1. Installa [uv](https://docs.astral.sh/uv/), se manca.
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Risultato atteso: `uv --version` risponde.
2. Crea l'ambiente e installa le dipendenze.
   ```bash
   uv sync
   ```
   Risultato atteso: la cartella `.venv/` esiste e nasce `uv.lock`, da tenere su git.

## 4. Avvio rapido

```bash
uv run python pipeline.py
```

Esegue i notebook in ordine e scrive il report. Il terminale stampa `✓ 01_file_formats`. Apri `out/01_file_formats.html`: quattro domande, tre figure, le conclusioni.

## 5. Uso passo per passo

I tempi vengono dalla prova di riferimento ([VALIDAZIONE §3](3_VALIDAZIONE.md#3-prestazioni)).

| # | operazione | comando | tempo e spazio attesi |
|---|---|---|---|
| 5.1 | rieseguire tutta l'analisi | `uv run python pipeline.py` | 51 s la prima volta, 6 s con la cache; 0,5 GB di RAM |
| 5.2 | rieseguire un solo notebook | `uv run python pipeline.py 01_file_formats` | come 5.1, per quel notebook |
| 5.3 | esplorare a mano | `uv run jupyter lab notebooks/` | — |
| 5.4 | rigenerare solo il report | `cd src && uv run python report.py 01 01_file_formats` | pochi secondi |

### 5.1 Rieseguire tutta l'analisi
- **Scopo:** rifare ogni passo, dai dati al report.
- **Comando:** `uv run python pipeline.py`
- **Legge:** `notebooks/`, `src/`, `reports/`; la cache in `data/` se c'è.
- **Scrive:** i notebook con i risultati dentro, `out/` (report HTML, figure, `facts.json`), `out/steps.jsonl` (tempo e spazio).
- **Tempo e spazio attesi:** 51 s la prima volta, quasi tutti per le misure; 6 s quando le misure sono già in `data/`.

### 5.2 Rieseguire un solo notebook
- **Scopo:** aggiornare un passo dopo una modifica.
- **Comando:** il nome del notebook, senza estensione, dopo `pipeline.py`.

### 5.3 Esplorare a mano
- **Scopo:** provare idee nel notebook. Ciò che resta va spostato in una funzione di `src/`.

### 5.4 Rigenerare solo il report
- **Scopo:** dopo aver cambiato solo il testo in `reports/`. I numeri e le figure sono quelli dell'ultima esecuzione.

## 6. Leggere i risultati

| output | cosa contiene | come si legge |
|---|---|---|
| `out/01_file_formats.html` | il report: domande, figure, conclusioni | si apre nel browser; è un file solo, con le figure dentro, e si consegna così |
| `out/fig/01_*.png` | le tre figure: pesi, zip, tempi | le stesse del report, per riusarle in una presentazione |
| `out/facts.json` | ogni numero citato nel report | se un numero del report sembra strano, si controlla qui |
| `notebooks/01_file_formats.ipynb` | il flusso con i risultati dentro | la tabella completa dei formati e delle misure |
| `out/steps.jsonl` | una riga per step: `step`, `wall_s`, `cpu_s`, `mem_peak_mb`, `disk_mb`, `status`; `cached` dice se le misure venivano dalla cache | lo step più lento è quello da guardare |

## 7. Configurazione

| parametro | dove | default | effetto |
|---|---|---|---|
| `rows` | `measures(rows=…)` nel notebook 01 | `50_000` | righe della tabella misurata; ogni valore ha la sua cache |
| `repeat` | `measures(repeat=…)` nel notebook 01 | `3` | ripetizioni di ogni misura di tempo; si tiene la più breve |
| `STEPS` | `pipeline.py` | `["01_file_formats"]` | i notebook eseguiti, in ordine |
| il testo del report | `reports/01.md` | — | `{{nome}}` prende un numero da `facts.json`, `![](fig:nome)` una figura |

## 8. Problemi frequenti

| sintomo | causa | soluzione |
|---|---|---|
| `KeyError: numbers missing from facts.json: […]` | il report cita un numero che il notebook non ha salvato con `fact()` | aggiungi `fact("nome", valore)` nella funzione di `src/` |
| `CellExecutionError` durante la pipeline | una cella del notebook è fallita | il messaggio dice quale; aprila con `uv run jupyter lab notebooks/` |
| i numeri non cambiano dopo una modifica a `formats.py` | le misure vengono dalla cache `data/measures_<righe>.parquet` | cancella `data/` e rilancia |
| `git status` mostra i notebook modificati | la pipeline li salva con i risultati dentro | si committano insieme al codice che li ha prodotti |

## 9. Manutenzione

- **Aggiornare i dati:** cancellare `data/`; la pipeline rifà le misure.
- **Aggiornare le dipendenze:** `uv lock --upgrade`, poi `uv run python pipeline.py`. Se il report esce uguale, si committa `uv.lock`.
- **Controllare tempo e spazio:** `out/steps.jsonl`, una riga per step.
- **Chi contattare:** __AUTHOR__.

## 10. Versione

Versione **v0.1.0** del **__DATE__**: prima versione, l'esempio di partenza generato da Skeleton __SKELETON_VERSION__. La storia completa è nella [DEV_ROADMAP §6](0_DEV_ROADMAP.md#6-storia).
