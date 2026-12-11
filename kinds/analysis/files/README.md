# __NAME__

Analisi di dati. Esempio di partenza: quali formati di file usiamo ogni giorno, perché sono nati, quanto pesano, quanto li riduce lo zip, quanto costa scriverli in RAM o su disco.

## Avvio rapido

```bash
uv sync                    # crea .venv e installa le dipendenze
uv run python pipeline.py  # esegue i notebook in ordine e scrive il report
```

Apri `out/01_file_formats.html`. Tempo e spazio di ogni step sono in `out/steps.jsonl`.

## Come è fatto

| cartella | ruolo |
|---|---|
| `src/` | le funzioni (`.py`): tutta la logica |
| `notebooks/` | il flusso dell'analisi, una domanda per sezione |
| `reports/` | il testo dei report (`.md`), con i numeri e le figure segnati come `{{numero}}` e `![](fig:nome)` |
| `out/` | gli output: report HTML, figure, numeri, log (si rigenera) |
| `data/` | cache (si rigenera, fuori da git) |

## Documentazione

Tutto in [`DOC/`](DOC/README.md): chi usa parte da [MANUALE](DOC/1_MANUALE.md), chi sviluppa da [DEV_ROADMAP](DOC/0_DEV_ROADMAP.md).
