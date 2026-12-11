```
config (Hydra) → dati (generatore o file) → finestre → rete (3 livelli) → Trainer (Lightning) → errore vs persistenza
                                                                        ↑
                                                         Optuna (mode=tune) ripete con altri iperparametri
```

| step | input | output | tempo | spazio |
|---|---|---|---|---|
| data | config | serie, DataModule | <dal log> | <dal log> |
| model | config | rete | <dal log> | <dal log> |
| fit | serie, rete | metriche in `runs/lightning/` | <dal log> | <dal log> |
| trial (tune) | config + proposta di Optuna | errore di validazione | <dal log> | <dal log> |

**Design pattern dichiarati**

| pattern | dove | perché |
|---|---|---|
| Registry | `registry.py` | generatori e modelli si registrano con un nome; il config sceglie per nome |
| Strategy | `data.py` | ogni generatore è un modo intercambiabile di creare una serie |
| Template Method | `model.py` | Lightning chiama gli hook (`training_step`, …) in un ordine fisso |
| Facade | `train.py`, `tune.py` | una funzione per caso d'uso nasconde dati, modello e trainer |
| Configurazione come iniezione delle dipendenze | `conf/`, Hydra | il config decide quali oggetti si costruiscono |
