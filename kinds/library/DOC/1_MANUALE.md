# Manuale

> **Per chi:** chi usa · **Risponde a:** a cosa serve, come si installa, si usa e si mantiene? · **Non contiene:** perché è fatto così (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), come è stato verificato (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. A cosa serve

- **Cosa fa:** allena una rete neurale a 3 livelli a prevedere il prossimo punto di una serie temporale, e mette il suo errore accanto a quello della persistenza ("domani come oggi"). Con un'opzione cerca gli iperparametri migliori.
- **Per chi:** chi costruisce una libreria di modelli di previsione e vuole partire da una struttura che funziona: configurazione, training, ricerca, test, misure.
- **Cosa non fa:** non salva il modello allenato; non prevede su dati nuovi fuori dal training; legge una sola colonna numerica.

## 2. Cosa ti serve

| cosa | dettaglio |
|---|---|
| sistema | Linux o macOS; [uv](https://docs.astral.sh/uv/), che porta Python 3.12 se manca; GPU facoltativa (`trainer.accelerator: auto`) |
| dati | nessuno: le serie sono sintetiche. Facoltativo: un file `.csv` o `.parquet` con una colonna numerica |
| accessi | nessuno |
| spazio su disco | circa 5,5 GB per `.venv/` (torch con le librerie CUDA); meno di 1 MB per `runs/` |
| tempo | la prima installazione: qualche minuto per scaricare torch; le successive: 2 s. Un allenamento: circa 8 s |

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
   Risultato atteso: la cartella `.venv/` esiste e nasce `uv.lock`, da tenere su git. La prima volta torch impiega qualche minuto.
3. Controlla che tutto funzioni.
   ```bash
   uv run pytest
   ```
   Risultato atteso: `9 passed`, in meno di 10 secondi.

## 4. Avvio rapido

```bash
uv run python -m __PACKAGE__
```

Allena la rete sul mix di serie per 10 epoche. L'ultima riga confronta la rete con la persistenza:

```
mix: val MSE 0.0037 vs persistence 0.0057 → better than the naive baseline
```

La rete serve solo se fa meglio. Tempo e spazio di ogni step sono in `runs/steps.jsonl`.

## 5. Uso passo per passo

I tempi vengono dalla prova di riferimento ([VALIDAZIONE §3](3_VALIDAZIONE.md#3-prestazioni)): CPU a 16 core, senza GPU.

| # | operazione | comando | tempo e spazio attesi |
|---|---|---|---|
| 5.1 | allenare | `uv run python -m __PACKAGE__` | 8 s, 0,9 GB di RAM |
| 5.2 | cambiare serie o parametri | `uv run python -m __PACKAGE__ data.kind=sine model.hidden=32` | come 5.1 |
| 5.3 | provare tutte le serie | `uv run python -m __PACKAGE__ -m data.kind=linear,sine,cosine,cube,mix` | 10 s per 5 serie |
| 5.4 | cercare gli iperparametri | `uv run python -m __PACKAGE__ mode=tune tune.n_trials=20` | 10 s per 10 prove da 5 epoche |
| 5.5 | usare i propri dati | `uv run python -m __PACKAGE__ data.source=dati.csv data.column=valore` | dipende dalla lunghezza della serie |

### 5.1 Allenare
- **Scopo:** allenare la rete e confrontarla con la persistenza.
- **Comando:** `uv run python -m __PACKAGE__`
- **Legge:** la configurazione in `src/__PACKAGE__/conf/config.yaml`.
- **Scrive:** `runs/lightning/<serie>/version_<n>/` (metriche in CSV), `runs/hydra/<data-ora>/` (il config usato), `runs/steps.jsonl` (tempo e spazio).
- **Tempo e spazio attesi:** 8 s, di cui meno di 1 s di training: il resto è il caricamento di torch e Lightning.

### 5.2 Cambiare serie o parametri
- **Scopo:** provare un'altra serie o un'altra rete senza toccare il codice.
- **Comando:** ogni valore del config si cambia con `chiave=valore`, es. `data.kind=cube data.noise=0.1`. I nomi sono in [§7](#7-configurazione).
- **Legge e scrive:** come 5.1.

### 5.3 Provare tutte le serie
- **Scopo:** un allenamento per serie, in sequenza (multirun di Hydra).
- **Comando:** `-m` e i valori separati da virgola.
- **Scrive:** un esito per serie nel terminale; le cartelle di Hydra in `runs/hydra/multirun/`.

### 5.4 Cercare gli iperparametri
- **Scopo:** Optuna prova combinazioni di `hidden`, `lr` e `dropout` e tiene la migliore.
- **Comando:** `mode=tune`; il numero di prove con `tune.n_trials`, le epoche di ogni prova con `tune.max_epochs`.
- **Scrive:** in fondo stampa i valori migliori e il comando per usarli, es. `python -m __PACKAGE__ model.hidden=80 model.lr=0.005496 model.dropout=0.2936`.

### 5.5 Usare i propri dati
- **Scopo:** la stessa rete su una serie vera.
- **Comando:** `data.source=<file .csv o .parquet> data.column=<colonna>`.
- **Legge:** una colonna numerica, in ordine di tempo. L'ultimo 20 % fa da validazione.

## 6. Leggere i risultati

| output | cosa contiene | come si legge |
|---|---|---|
| ultima riga del terminale | errore della rete e della persistenza sulla validazione | `better`: la rete serve; `not better`: per questa serie basta la persistenza |
| `runs/lightning/<serie>/version_<n>/metrics.csv` | `train_loss` per passo, `val_loss` per epoca | la `val_loss` deve scendere; se risale, la rete sta imparando a memoria |
| `runs/lightning/<serie>/version_<n>/hparams.yaml` | gli iperparametri della rete | per sapere con cosa è stato ottenuto un risultato |
| `runs/hydra/<data-ora>/.hydra/config.yaml` | il config completo di quell'esecuzione | per rifarla uguale |
| `runs/steps.jsonl` | una riga per step: `step`, `parent`, `wall_s`, `cpu_s`, `mem_peak_mb`, `disk_mb`, `status` | lo step con il `wall_s` o il `mem_peak_mb` più alto è quello da guardare |

## 7. Configurazione

Tutto sta in `src/__PACKAGE__/conf/config.yaml`; ogni valore si cambia anche da riga di comando.

| parametro | dove | default | effetto |
|---|---|---|---|
| `mode` | config | `train` | `train` allena una volta, `tune` cerca gli iperparametri |
| `seed` | config | `0` | stessa seed, stesso risultato |
| `data.kind` | config | `mix` | la serie sintetica: `linear`, `sine`, `cosine`, `cube`, `mix` |
| `data.source` | config | `synthetic` | oppure il percorso di un `.csv` o `.parquet` |
| `data.column` | config | `value` | la colonna letta dal file |
| `data.length`, `data.noise` | config | `2000`, `0.05` | punti della serie e rumore aggiunto |
| `data.window`, `data.horizon` | config | `32`, `1` | punti che la rete vede e punti che prevede |
| `data.val_fraction` | config | `0.2` | la parte finale tenuta per la validazione |
| `model.hidden`, `model.dropout`, `model.lr` | config | `64`, `0.0`, `0.001` | larghezza della rete, dropout, learning rate |
| `trainer.max_epochs` | config | `10` | epoche di un allenamento |
| `trainer.accelerator` | config | `auto` | `cpu`, `gpu` o `auto` |
| `tune.n_trials`, `tune.max_epochs`, `tune.timeout` | config | `10`, `5`, `null` | prove di Optuna, epoche per prova, tempo massimo in secondi |

## 8. Problemi frequenti

| sintomo | causa | soluzione |
|---|---|---|
| `uv sync` lento o disco pieno | torch con le librerie CUDA pesa circa 5,5 GB | lascialo finire una volta: le volte dopo uv riusa la cache |
| `not better than the naive baseline` | non è un errore: su quella serie la rete non batte la persistenza (succede con `cube`) | prova più epoche, un'altra finestra, o accetta la persistenza |
| `Could not override 'data.x'` | il nome del parametro è sbagliato | controlla i nomi in [§7](#7-configurazione) |
| `KeyError: unknown generator '…'` | `data.kind` non è tra le serie registrate | usa uno dei nomi in [§7](#7-configurazione) |
| `ValueError: … only .csv and .parquet are read` | `data.source` ha un'altra estensione | converti il file in CSV o Parquet |
| `KeyError` con il nome di una colonna | `data.column` non esiste nel file | passa il nome giusto con `data.column=` |

## 9. Manutenzione

- **Aggiornare i dati:** basta cambiare `data.source`; `runs/` si può cancellare in ogni momento, si rigenera.
- **Aggiornare le dipendenze:** `uv lock --upgrade`, poi `uv run pytest` e l'avvio rapido. Se passano, si committa `uv.lock`.
- **Controllare tempo e spazio:** `runs/steps.jsonl`, una riga per step.
- **Chi contattare:** __AUTHOR__.

## 10. Versione

Versione **v0.1.0** del **__DATE__**: prima versione, l'esempio di partenza generato da Skeleton __SKELETON_VERSION__. La storia completa è nella [DEV_ROADMAP §6](0_DEV_ROADMAP.md#6-storia).
