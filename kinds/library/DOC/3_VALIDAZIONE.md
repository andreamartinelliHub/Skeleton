# Validazione

> **Per chi:** chi valuta · **Risponde a:** cosa è stato verificato, con che risultato, con quali limiti? · **Non contiene:** i prossimi passi (→ [DEV_ROADMAP §2](0_DEV_ROADMAP.md#2-prossimi-passi)), come si usa (→ [MANUALE](1_MANUALE.md))

I risultati vengono dalla prova di riferimento di Skeleton: progetto appena generato, Linux, CPU a 16 core, senza GPU, Python 3.12, torch 2.15, Lightning 2.6, Optuna 5.1, Hydra 1.3. Rieseguili sulla tua macchina e aggiorna questa pagina.

## 1. Verifiche

| # | obiettivo | requisito | metodo | esito |
|---|---|---|---|---|
| <a id="v1"></a>V1 | test e installazione | R1, R3 | `uv sync`, poi `uv run pytest` | superata |
| <a id="v2"></a>V2 | la rete batte la persistenza sul mix | R2 | `uv run python -m __PACKAGE__` | superata |
| <a id="v3"></a>V3 | multirun su tutte le serie | R4 | `-m data.kind=linear,sine,cosine,cube,mix` | superata (la rete perde sul cubo, vedi §4) |
| <a id="v4"></a>V4 | ricerca degli iperparametri | R5 | `mode=tune`, 10 prove | superata |
| <a id="v5"></a>V5 | log di tempo e spazio | R6 | lettura di `runs/steps.jsonl` dopo V2–V4 | superata |

## 2. Risultati

### V1 · Test e installazione
- **Risultato:** `9 passed` in 7,9 s. `uv sync` in 1,7 s con la cache di uv già piena.
- **Si rigenera con:** `uv sync && uv run pytest`

### V2 · La rete batte la persistenza sul mix
- **Risultato:** MSE di validazione 0,0037 contro 0,0057 della persistenza: il 35 % in meno.
- **Figura:** le curve sono in `runs/lightning/mix/version_0/metrics.csv`.
- **Si rigenera con:** `uv run python -m __PACKAGE__`

### V3 · Multirun su tutte le serie

| serie | MSE rete | MSE persistenza | la rete serve? |
|---|---|---|---|
| linear | 0,0029 | 0,0056 | sì |
| sine | 0,0033 | 0,0060 | sì |
| cosine | 0,0034 | 0,0059 | sì |
| cube | 0,0098 | 0,0056 | **no** |
| mix | 0,0037 | 0,0057 | sì |

- **Si rigenera con:** `uv run python -m __PACKAGE__ -m data.kind=linear,sine,cosine,cube,mix`

### V4 · Ricerca degli iperparametri
- **Risultato:** migliore MSE 0,0038 con `hidden=80`, `lr=0.0055`, `dropout=0.29`, dopo 10 prove da 5 epoche. Il comando per usarli viene stampato.
- **Si rigenera con:** `uv run python -m __PACKAGE__ mode=tune`

### V5 · Log di tempo e spazio
- **Risultato:** 65 righe dopo V2–V4, tutte con `status: ok`: una per step (`data`, `model`, `fit`, `trial`) e una per esecuzione (`run:train`, `run:tune`).
- **Si rigenera con:** qualunque comando; il log si allunga, non si riscrive.

## 3. Prestazioni

- **Allenamento completo:** 8,1 s e 0,9 GB di RAM per l'intero comando. Il training vero (`fit`) dura meno di 1 s: il resto è il caricamento di torch e Lightning.
- **Multirun su 5 serie:** 10,3 s. **Ricerca da 10 prove:** 10,3 s.
- **Step più pesante:** `run:train`, per il caricamento delle librerie (6,8 s, 758 MB).
- **Spazio:** `.venv/` circa 5,5 GB; `runs/` 260 kB dopo tutte le prove.

## 4. Rischi e limiti

| rischio o limite | impatto | come si mitiga |
|---|---|---|
| sul cubo la rete perde contro la persistenza: in validazione i valori escono dall'intervallo visto in training | medio | è il motivo per cui la persistenza si stampa sempre; per serie con trend servono altre finestre o altri modelli |
| la ricerca con 5 epoche per prova non batte il default con 10 (0,0038 contro 0,0037) | basso | per una ricerca vera: più prove e `tune.max_epochs` uguale a `trainer.max_epochs` |
| una sola seed e una sola divisione train/validazione | medio | ripetere con più `seed` prima di trarre conclusioni |
| solo serie sintetiche; nessuna prova su GPU | medio | la prima prova sui dati veri e su GPU va aggiunta qui |

## 5. Conclusioni

- La struttura funziona: installazione, test, training, multirun e ricerca girano senza modifiche e misurano ogni step.
- La rete serve su 4 serie su 5. Sul cubo no: è un esempio reale di quando un modello non vale la pena.
- Non si può ancora usare in produzione: il modello non si salva e non c'è una funzione di previsione ([DEV_ROADMAP §2](0_DEV_ROADMAP.md#2-prossimi-passi)).
