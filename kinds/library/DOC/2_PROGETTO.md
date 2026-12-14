# Progetto

> **Per chi:** chi valuta · **Risponde a:** quale problema risolve, con quali requisiti, come è costruita la soluzione? · **Non contiene:** il registro delle decisioni (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), i termini (→ [GLOSSARIO](GLOSSARIO.md)), gli esiti (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Il caso d'uso

- **Problema:** prevedere il prossimo valore di una serie temporale, e sapere se una rete neurale serve davvero o se basta ripetere l'ultimo valore.
- **Chi lo usa:** chi sviluppa modelli di previsione e vuole una libreria ordinata: configurazione, dati, modelli, training e ricerca separati.
- **Scenario:** si sceglie una serie, sintetica o da file; si allena; si legge l'errore della rete accanto a quello della persistenza; si cercano iperparametri migliori; si ripete su tutte le serie per vedere dove la rete non basta.
- **Domande a cui risponde:**
  - la rete batte la persistenza?
  - su quali serie no?
  - con quali iperparametri va meglio?
  - quanto costano, in tempo e memoria, i dati, il modello e il training?

## 2. Requisiti

| # | requisito | criterio di accettazione | verifica |
|---|---|---|---|
| R1 | l'esempio gira subito dopo l'installazione | test e avvio rapido senza modifiche, in meno di un minuto | [V1](3_VALIDAZIONE.md#v1) |
| R2 | la rete serve sulla serie di default | sul mix, MSE di validazione minore di quello della persistenza | [V2](3_VALIDAZIONE.md#v2) |
| R3 | ogni pezzo ha un test veloce | `uv run pytest` passa in meno di 30 s | [V1](3_VALIDAZIONE.md#v1) |
| R4 | ogni parametro si cambia da riga di comando | `chiave=valore` e multirun su tutte le serie, senza toccare il codice | [V3](3_VALIDAZIONE.md#v3) |
| R5 | la ricerca restituisce iperparametri usabili | stampa i valori migliori e il comando per usarli | [V4](3_VALIDAZIONE.md#v4) |
| R6 | tempo e spazio di ogni step sono registrati | una riga per step in `runs/steps.jsonl`, con `status: ok` | [V5](3_VALIDAZIONE.md#v5) |

## 3. Il sistema

```
config (Hydra) → dati (generatore o file) → finestre → rete (3 livelli) → Trainer (Lightning) → errore vs persistenza
                                                                        ↑
                                                         Optuna (mode=tune) ripete con altri iperparametri
```

Tempo e spazio dalla prova di riferimento ([VALIDAZIONE §3](3_VALIDAZIONE.md#3-prestazioni)); lo spazio è la memoria di picco sopra quella di partenza.

| step | input | output | tempo | spazio |
|---|---|---|---|---|
| data | config | serie, DataModule | meno di 0,01 s | 0,5 MB |
| model | config | rete da 6.337 parametri | meno di 0,01 s | 1,2 MB |
| fit | serie, rete | metriche in `runs/lightning/` | 0,2–0,6 s per 10 epoche | 11 MB |
| trial (tune) | config + proposta di Optuna | errore di validazione | 0,2–0,3 s per 5 epoche | 13 MB |
| run:train | tutto il training, con il caricamento delle librerie | la riga finale | 6,8 s | 758 MB |

**Design pattern dichiarati**

| pattern | dove | perché |
|---|---|---|
| Registry | `registry.py` | generatori e modelli si registrano con un nome; il config sceglie per nome |
| Strategy | `data.py` | ogni generatore è un modo intercambiabile di creare una serie |
| Template Method | `model.py` | Lightning chiama gli hook (`training_step`, …) in un ordine fisso |
| Facade | `train.py`, `tune.py` | una funzione per caso d'uso nasconde dati, modello e trainer |
| Configurazione come iniezione delle dipendenze | `conf/`, Hydra | il config decide quali oggetti si costruiscono |

## 4. Struttura della consegna

| file o cartella | ruolo |
|---|---|
| `src/__PACKAGE__/` | la libreria |
| `src/__PACKAGE__/conf/config.yaml` | tutti i parametri, con un commento ciascuno |
| `src/__PACKAGE__/__main__.py` | la riga di comando (Hydra) |
| `src/__PACKAGE__/registry.py`, `data.py`, `model.py` | registro, dati, rete |
| `src/__PACKAGE__/train.py`, `tune.py` | i due casi d'uso |
| `src/__PACKAGE__/track.py` | tempo e spazio di ogni step |
| `tests/` | test veloci di ogni pezzo |
| `README.md`, `README.html` | ingresso: avvio rapido, la sfida tra rete e persistenza, cosa si può fare, come è fatto; l'html è lo stesso testo da leggere nel browser |
| `example.html` | il toy-example spiegato, con i risultati di un'esecuzione vera; si riscrive o si toglie con l'esempio |
| `DOC/` | la documentazione |
| `CHANGELOG.md` | una sezione per versione |
| `pyproject.toml`, `uv.lock` | dipendenze e versione; `uv.lock` nasce al primo `uv sync` |
| `runs/` | output di ogni esecuzione (fuori da git) |

## 5. Scelte di fondo

- [P1](0_DEV_ROADMAP.md#p1): ogni risultato si confronta con la persistenza.
- [P2](0_DEV_ROADMAP.md#p2): la validazione è l'ultima parte della serie, mai punti mescolati.
- [S1](0_DEV_ROADMAP.md#s1): il config sceglie per nome, il registro costruisce.
