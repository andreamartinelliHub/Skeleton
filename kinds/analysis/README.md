# __NAME__

Analisi di dati. Il toy-example: quali formati di file usiamo ogni giorno, perché sono nati, quanto pesano, quanto li riduce lo zip, quanto costa scriverli in RAM o su disco.

Questo README è anche in [README.html](README.html).

## Avvio rapido

```bash
uv sync                    # crea .venv e installa le dipendenze
uv run python pipeline.py  # esegue i notebook in ordine e scrive il report
```

Apri `out/01_file_formats.html`: quattro domande, tre figure, le conclusioni.

## Cosa si può fare

| cosa | comando |
|---|---|
| rifare tutta l'analisi | `uv run python pipeline.py` |
| un solo notebook | `uv run python pipeline.py 01_file_formats` |
| esplorare a mano | `uv run jupyter lab notebooks/` |
| solo il report, dopo aver cambiato il testo | `cd src && uv run python report.py 01 01_file_formats` |

## Come è fatto

```
__NAME__/
├── pipeline.py      esegue i notebook in ordine, ognuno con tempo e spazio
├── notebooks/       il flusso dell'analisi, una domanda per sezione
├── src/             le funzioni: tutta la logica
├── reports/         il testo dei report, con i posti per numeri e figure
├── out/             report HTML, figure, numeri, log (si rigenera, fuori da git)
├── data/            la cache delle misure (si rigenera, fuori da git)
├── DOC/             la documentazione
└── pyproject.toml   le dipendenze
```

Funzioni in `.py`, flusso nei notebook, testo in `.md`, report in `.html`.

## Documentazione

Tutto in [`DOC/`](DOC/README.md): chi usa parte dal [MANUALE](DOC/1_MANUALE.md), chi sviluppa dalla [DEV_ROADMAP](DOC/0_DEV_ROADMAP.md).
