# __NAME__

Libreria Python. Esempio di partenza: una rete neurale a 3 livelli prevede il prossimo valore di una serie sintetica (lineare, seno, coseno, cubo o un loro mix).

## Avvio rapido

```bash
uv sync                          # crea .venv e installa le dipendenze
uv run python -m __PACKAGE__     # allena sul mix e confronta con la persistenza
```

| cosa | comando |
|---|---|
| un'altra serie | `uv run python -m __PACKAGE__ data.kind=sine` |
| tutte le serie | `uv run python -m __PACKAGE__ -m data.kind=linear,sine,cosine,cube,mix` |
| ricerca degli iperparametri | `uv run python -m __PACKAGE__ mode=tune` |
| i tuoi dati | `uv run python -m __PACKAGE__ data.source=path/to/file.csv data.column=value` |
| test | `uv run pytest` |

Tempo e spazio di ogni step finiscono in `runs/steps.jsonl`.

## Documentazione

Tutto in [`DOC/`](DOC/README.md): chi usa parte da [MANUALE](DOC/1_MANUALE.md), chi sviluppa da [DEV_ROADMAP](DOC/0_DEV_ROADMAP.md).
