| # | operazione | comando | tempo e spazio attesi |
|---|---|---|---|
| 5.1 | allenare | `uv run python -m __PACKAGE__` | <dal log> |
| 5.2 | cambiare serie o parametri | `uv run python -m __PACKAGE__ data.kind=sine model.hidden=32` | <dal log> |
| 5.3 | provare tutte le serie | `uv run python -m __PACKAGE__ -m data.kind=linear,sine,cosine,cube,mix` | <dal log> |
| 5.4 | cercare gli iperparametri | `uv run python -m __PACKAGE__ mode=tune tune.n_trials=20` | <dal log> |
| 5.5 | usare i propri dati | `uv run python -m __PACKAGE__ data.source=dati.csv data.column=valore` | <dal log> |

### 5.1 Allenare
- **Scopo:** allenare la rete e confrontarla con la persistenza.
- **Comando:** `uv run python -m __PACKAGE__`
- **Legge:** la configurazione in `src/__PACKAGE__/conf/config.yaml`.
- **Scrive:** `runs/lightning/` (le metriche per epoca, in CSV), `runs/steps.jsonl` (tempo e spazio).

### 5.2 Cambiare serie o parametri
- **Scopo:** provare un'altra serie o un'altra rete senza toccare il codice.
- **Comando:** ogni valore del config si cambia con `chiave=valore`, es. `data.kind=cube data.noise=0.1`.
- **Legge e scrive:** come 5.1.

### 5.3 Provare tutte le serie
- **Scopo:** un allenamento per serie, in sequenza (multirun di Hydra).
- **Comando:** `-m` e i valori separati da virgola.
- **Scrive:** un esito per serie; le cartelle di Hydra in `runs/hydra/multirun/`.

### 5.4 Cercare gli iperparametri
- **Scopo:** Optuna prova combinazioni di `hidden`, `lr` e `dropout` e tiene la migliore.
- **Comando:** `mode=tune`; il numero di prove con `tune.n_trials`.
- **Scrive:** in fondo stampa i valori migliori e il comando per usarli.

### 5.5 Usare i propri dati
- **Scopo:** la stessa rete su una serie vera.
- **Comando:** `data.source=<file .csv o .parquet> data.column=<colonna>`.
- **Legge:** una colonna numerica, in ordine di tempo.
