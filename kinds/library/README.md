# __NAME__

Libreria Python. Il toy-example: **una rete neurale contro la persistenza**. Dati i 32 punti passati di una serie, la rete prevede il prossimo; la persistenza ripete l'ultimo. La rete serve solo se sbaglia meno.

Questo README è anche in [README.html](README.html).

## Avvio rapido

```bash
uv sync                          # crea .venv e installa le dipendenze
uv run python -m __PACKAGE__     # allena la rete sulla serie mix e la confronta con la persistenza
```

L'ultima riga dà il verdetto: `mix: val MSE 0.0037 vs persistence 0.0057 → better than the naive baseline`.

## La sfida

| | |
|---|---|
| la rete | 32 punti → 64 → 64 → 1: tre livelli lineari, 6.337 parametri; 10 epoche, meno di un secondo su CPU |
| la persistenza | il prossimo valore è uguale all'ultimo: non impara nulla, ed è il minimo da battere |
| le serie | 5 serie sintetiche (lineare, seno, coseno, cubo, mix), 2.000 punti più rumore; il primo 80 % allena, l'ultimo 20 % valuta |
| il verdetto | l'errore quadratico medio (MSE) di rete e persistenza sugli stessi punti di validazione |

| serie | rete | persistenza | la rete serve? |
|---|---|---|---|
| `linear` | 0,0029 | 0,0056 | sì, 48 % meno errore |
| `sine` | 0,0033 | 0,0060 | sì, 45 % meno errore |
| `cosine` | 0,0034 | 0,0059 | sì, 42 % meno errore |
| `cube` | 0,0098 | 0,0056 | **no**, 75 % più errore |
| `mix` | 0,0037 | 0,0057 | sì, 35 % meno errore |

Sul cubo la rete perde: in validazione i valori escono dall'intervallo visto in training, e la rete non sa andare oltre ciò che ha visto.

## Cosa si può fare

| cosa | comando |
|---|---|
| la sfida su un'altra serie | `uv run python -m __PACKAGE__ data.kind=sine` |
| la sfida su tutte le serie | `uv run python -m __PACKAGE__ -m data.kind=linear,sine,cosine,cube,mix` |
| una rete più grande | `uv run python -m __PACKAGE__ model.hidden=128` |
| cercare la rete che batte di più la persistenza | `uv run python -m __PACKAGE__ mode=tune` |
| la sfida sulla tua serie | `uv run python -m __PACKAGE__ data.source=dati.csv data.column=valore` |
| test | `uv run pytest` |

## Come è fatto

```
__NAME__/
├── src/__PACKAGE__/
│   ├── conf/config.yaml   serie, finestra, rete, epoche: cambiabili da riga di comando
│   ├── data.py            le 5 serie, le finestre da 32 punti, lo split nel tempo
│   ├── model.py           la rete a 3 livelli
│   ├── train.py           allena la rete e calcola la persistenza sugli stessi punti
│   ├── tune.py            cerca la rete migliore (Optuna)
│   ├── registry.py        serie e reti scelte per nome dal config
│   └── track.py           tempo e spazio di ogni step, in runs/steps.jsonl
├── tests/                 test veloci di ogni pezzo
├── DOC/                   la documentazione
├── CHANGELOG.md           una sezione per versione
└── pyproject.toml         dipendenze e versione
```

## Documentazione

Tutto in [`DOC/`](DOC/README.md): chi usa parte dal [MANUALE](DOC/1_MANUALE.md), chi sviluppa dalla [DEV_ROADMAP](DOC/0_DEV_ROADMAP.md).
