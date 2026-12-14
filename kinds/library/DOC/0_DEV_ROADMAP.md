# Roadmap per chi sviluppa

> **Per chi:** chi mantiene o sviluppa · **Risponde a:** da dove viene, dove è, dove va, perché è fatto così? · **Non contiene:** istruzioni d'uso (→ [MANUALE](1_MANUALE.md)), esiti delle verifiche (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Stato

Versione **v0.1.0** del **__DATE__**, generata da Skeleton __SKELETON_VERSION__.

| componente | stato | nota |
|---|---|---|
| dati | fatto | 5 serie sintetiche registrate; lettura di una colonna da `.csv` o `.parquet` |
| rete | fatto | `mlp`: 3 livelli lineari, 6.337 parametri con i valori di default |
| training | fatto | Lightning, CSV delle metriche, confronto con la persistenza |
| ricerca degli iperparametri | fatto | Optuna (TPE) su `hidden`, `lr`, `dropout` |
| configurazione | fatto | Hydra: un file, ogni valore sovrascrivibile, multirun |
| tempo e spazio | fatto | `track.py`, una riga JSON per step |
| test | fatto | 9 test, meno di 10 s |
| salvataggio del modello | da fare | `enable_checkpointing=False`: oggi non si salva nulla |
| previsione su dati nuovi | da fare | manca una funzione `predict` |

## 2. Prossimi passi

| priorità | cosa | perché | dipende da | decisione |
|---|---|---|---|---|
| 1 | sostituire l'esempio con il problema vero: i dati, poi il modello | l'esempio serve a partire, non è il prodotto | — | [P1](#p1) |
| 2 | salvare il modello migliore e aggiungere `predict` | senza, la libreria non si usa fuori dal training | 1 | — |
| 3 | un test che allena per 1 epoca | oggi i test provano i pezzi, non il percorso intero | — | [S1](#s1) |
| 4 | ripetere le verifiche con più seed | un solo risultato può essere fortuna | 1 | [P1](#p1) |
| 5 | primo tag `v0.1.0` | ogni versione è un tag | — | — |

## 3. Decisioni di fondo

P = problema (dati, dominio) · S = soluzione (codice, struttura, strumenti).

| # | decisione | stato |
|---|---|---|
| [P1](#p1) | ogni risultato si confronta con la persistenza | valida |
| [P2](#p2) | la validazione è l'ultima parte della serie | valida |
| [S1](#s1) | il config sceglie per nome, il registro costruisce | valida |
| S2 | il ciclo di training è di Lightning: la rete scrive solo gli hook | valida |
| S3 | una funzione per caso d'uso (`train`, `tune`) nasconde dati, modello e trainer | valida |
| S4 | tempo e spazio di ogni step in `runs/steps.jsonl` | valida |

<a id="p1"></a>
### P1 · Ogni risultato si confronta con la persistenza · __DATE__ · valida
- **Ipotesi:** su una serie temporale "domani come oggi" è già un buon previsore. Un errore basso, da solo, non dice se il modello serve.
- **Tesi:** ogni training calcola anche l'MSE della persistenza sulla stessa validazione e stampa se la rete fa meglio.
- **Dimostrazione:** [VALIDAZIONE V3](3_VALIDAZIONE.md#v3): la rete batte la persistenza su 4 serie su 5, non sul cubo.
- **Conseguenze:** un modello nuovo è utile solo se batte la persistenza; la riga finale lo dice senza aprire i log.

<a id="p2"></a>
### P2 · La validazione è l'ultima parte della serie · __DATE__ · valida
- **Ipotesi:** mescolare i punti di una serie fa vedere il futuro al modello, e l'errore di validazione diventa ottimista.
- **Tesi:** training sul primo 80 %, validazione sull'ultimo 20 %. Le finestre di validazione possono guardare indietro nel training, mai avanti.
- **Dimostrazione:** `tests/test_smoke.py::test_split_in_time`.
- **Conseguenze:** l'errore misura l'estrapolazione. Su una serie che cresce, come il cubo, la validazione contiene valori mai visti.

<a id="s1"></a>
### S1 · Il config sceglie per nome, il registro costruisce · __DATE__ · valida
- **Ipotesi:** serie e modelli cambiano spesso; il codice che allena non deve cambiare con loro.
- **Tesi:** ogni pezzo intercambiabile si registra con un nome (`@GENERATORS.register("sine")`, `@MODELS.register("mlp")`). Il config sceglie il nome (`data.kind`, `model.name`), Hydra permette di cambiarlo da riga di comando.
- **Dimostrazione:** `test_registry_errors`; il multirun di [VALIDAZIONE V3](3_VALIDAZIONE.md#v3) cambia serie senza toccare il codice.
- **Conseguenze:** un modello nuovo è una classe registrata in `model.py` più un nome nel config; `train.py` non cambia.

## 4. Punti fragili

| punto | rischio | segnale | cosa fare |
|---|---|---|---|
| versioni delle dipendenze | `pyproject.toml` usa solo `>=`: una nuova versione di torch, Lightning o Hydra può rompere qualcosa | `uv run pytest` fallisce dopo `uv lock --upgrade` | tenere `uv.lock` su git; aggiornare apposta, mai per caso |
| nome della metrica | `train.py` legge `callback_metrics["val_loss"]`: se `model.py` la chiama in un altro modo, `KeyError` alla fine del training | errore dopo l'ultima epoca | cambiare i due nomi insieme |
| cartella di lavoro | `runs/` è relativo alla cartella da cui si lancia | `runs/` compare in un'altra cartella | lanciare dalla radice del progetto |
| memoria negli step brevi | `track.py` legge la memoria ogni 50 ms: per step più brevi il picco è approssimato | `mem_peak_mb` a 0 su step veloci | guardare il picco degli step lunghi (`fit`, `run:*`) |
| GPU e `deterministic=True` | non provato su GPU: alcune operazioni non deterministiche si fermano con errore | `RuntimeError` che cita il determinismo | provare su GPU e annotarlo in VALIDAZIONE |

## 5. Come si sviluppa

1. **Decisione:** un blocco in §3 prima del codice, se cambia un'ipotesi o una scelta.
2. **Codice:** una serie nuova è una funzione in `data.py` con `@GENERATORS.register("nome")`; un modello nuovo è un `LightningModule` in `model.py` con `@MODELS.register("nome")`; ogni parametro nuovo va in `conf/config.yaml`, con un commento.
3. **Pipeline:** `uv run python -m __PACKAGE__`; il log di tempo e spazio è `runs/steps.jsonl`.
4. **Verifica:** `uv run pytest`, poi l'avvio rapido: la rete deve ancora battere la persistenza sul mix.
5. **Commit e push:** secondo la strategia git qui sotto.
6. **Rilascio:** versione in `pyproject.toml` e in `src/__PACKAGE__/__init__.py`, una sezione in `CHANGELOG.md`, il tag, una riga in §6, [MANUALE §10](1_MANUALE.md#10-versione).

### Strategia git

- **`main` è sempre funzionante e rilasciabile.** Ogni cambiamento nasce su un ramo: `feat/<cosa>` per una funzione nuova, `fix/<cosa>` per una correzione.
- **Merge su `main` con una pull request**, anche lavorando da soli: è il momento della revisione, e i test devono passare.
- **Un commit per punto chiuso**, con messaggi di una riga in italiano: `[ADD]: …`, `[MOD]: …`, `[DEL]: …`. Presente, terza persona, maiuscola iniziale. Nessun corpo, nessun trailer.
- **Versioni semantiche come tag** su `main`: `vMAJOR.MINOR.PATCH`. MAJOR se cambia l'interfaccia, MINOR per una funzione nuova, PATCH per una correzione.
- **A ogni tag** si aggiornano `CHANGELOG.md`, la versione in `pyproject.toml` e in `__init__.py`, e una riga in §6.
- **Mai su git:** dati, `runs/`, checkpoint, segreti (`.env`). Stanno nel `.gitignore`.

## 6. Storia

| versione | data | cosa cambia | decisioni |
|---|---|---|---|
| v0.1.0 | __DATE__ | esempio di partenza generato da Skeleton __SKELETON_VERSION__ | P1, P2, S1 |

**Decisioni superate**

Nessuna, per ora.
