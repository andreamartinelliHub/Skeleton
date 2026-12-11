| file o cartella | ruolo |
|---|---|
| `src/__PACKAGE__/` | la libreria |
| `src/__PACKAGE__/conf/config.yaml` | tutti i parametri, con un commento ciascuno |
| `src/__PACKAGE__/__main__.py` | la riga di comando (Hydra) |
| `src/__PACKAGE__/registry.py`, `data.py`, `model.py` | registro, dati, rete |
| `src/__PACKAGE__/train.py`, `tune.py` | i due casi d'uso |
| `src/__PACKAGE__/track.py` | tempo e spazio di ogni step |
| `tests/` | test veloci di ogni pezzo |
| `DOC/` | la documentazione |
| `CHANGELOG.md` | una sezione per versione |
| `runs/` | output di ogni esecuzione (fuori da git) |
