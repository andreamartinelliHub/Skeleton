| # | operazione | comando | tempo e spazio attesi |
|---|---|---|---|
| 5.1 | rieseguire tutta l'analisi | `uv run python pipeline.py` | <dal log> |
| 5.2 | rieseguire un solo notebook | `uv run python pipeline.py 01_file_formats` | <dal log> |
| 5.3 | esplorare a mano | `uv run jupyter lab notebooks/` | — |
| 5.4 | rigenerare solo il report | `cd src && uv run python report.py 01 01_file_formats` | pochi secondi |

### 5.1 Rieseguire tutta l'analisi
- **Scopo:** rifare ogni passo, dai dati al report.
- **Comando:** `uv run python pipeline.py`
- **Legge:** `notebooks/`, `src/`, `reports/`; la cache in `data/` se c'è.
- **Scrive:** i notebook con i risultati, `out/` (report HTML, figure, `facts.json`), `out/steps.jsonl` (tempo e spazio).

### 5.2 Rieseguire un solo notebook
- **Scopo:** aggiornare un passo dopo una modifica.
- **Comando:** il nome del notebook dopo `pipeline.py`.

### 5.3 Esplorare a mano
- **Scopo:** provare idee nel notebook. Ciò che resta va spostato in una funzione di `src/`.

### 5.4 Rigenerare solo il report
- **Scopo:** dopo aver cambiato solo il testo in `reports/`.
