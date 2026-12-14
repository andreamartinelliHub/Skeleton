# Skeleton · consegna v0.2.0

Un progetto per cominciare un nuovo progetto partendo da una struttura di default scelta in base al task. Crea il progetto da un blueprint con il codice e la documentazione già scritta per quel toy-example, il primo commit e, se richiesto, il repository su GitHub.

| | |
|---|---|
| versione | v0.2.0, con le modifiche in corso descritte in [DEV_ROADMAP §6](0_DEV_ROADMAP.md#6-storia) |
| data | 2026-12-11 |
| deliverable | il comando `skeleton`, tre blueprint (`library`, `analysis`, `website`) e il modello della documentazione |
| autori | Andrea Martinelli |
| contatto | Andrea Martinelli |

## Da dove partire

- **Chi usa** → [1_MANUALE.md](1_MANUALE.md): basta da solo per creare un progetto e provarne il toy-example.
- **Chi mantiene o sviluppa** → [0_DEV_ROADMAP.md](0_DEV_ROADMAP.md): stato, prossimi passi, decisioni, come si aggiunge o si cambia un blueprint.

## Struttura della documentazione

È la stessa struttura che Skeleton dà a ogni nuovo progetto creato.

| file | per chi | risponde a |
|---|---|---|
| [0_DEV_ROADMAP.md](0_DEV_ROADMAP.md) | chi mantiene o sviluppa | da dove viene, dove è, dove va, perché è fatto così? |
| [1_MANUALE.md](1_MANUALE.md) | chi usa | a cosa serve? come lo installo, lo uso, lo mantengo? |
| [2_PROGETTO.md](2_PROGETTO.md) | chi valuta | quale problema risolve? come è fatto? cosa contiene la consegna? |
| [3_VALIDAZIONE.md](3_VALIDAZIONE.md) | chi valuta | cosa è stato verificato? con che risultati? quali limiti? |
| [GLOSSARIO.md](GLOSSARIO.md) | tutti | cosa significano i termini? |
| [RATIONALE.md](RATIONALE.md) | chi scrive o legge la documentazione | con quali regole è costruita? |
| [allegati/](allegati/README.md) | chi cerca il dettaglio | il dettaglio che appesantirebbe una sezione |

## Il pacchetto

| cartella | contenuto |
|---|---|
| `DOC/` | questi documenti: la documentazione di Skeleton |
| `skeleton/` | il comando, solo libreria standard di Python |
| `kinds/` | i blueprint: per ognuno il codice del toy-example e la sua documentazione |
| `template/DOC/` | il modello della documentazione: struttura e guida, senza contenuto |

Il dettaglio dei file è in [PROGETTO §4](2_PROGETTO.md#4-struttura-della-consegna).
