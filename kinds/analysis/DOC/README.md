# __NAME__ · consegna v0.1.0

Analisi di dati. Esempio di partenza: quali formati di file usiamo ogni giorno, perché sono nati, quanto pesano, quanto li riduce lo zip, quanto costa scriverli in RAM o su disco.

| | |
|---|---|
| versione | v0.1.0 |
| data | __DATE__ |
| deliverable | il report `out/01_file_formats.html` e la pipeline che lo rigenera |
| autori | __AUTHOR__ |
| contatto | __AUTHOR__ |

Questa documentazione descrive l'esempio generato da Skeleton __SKELETON_VERSION__. Quando l'esempio lascia il posto all'analisi vera, si riscrive sezione per sezione: la struttura resta.

## Da dove partire

- **Chi usa** → [1_MANUALE.md](1_MANUALE.md): basta da solo per rigenerare il report e leggerlo.
- **Chi mantiene o sviluppa** → [0_DEV_ROADMAP.md](0_DEV_ROADMAP.md): stato, prossimi passi, decisioni, come si aggiunge un notebook.

## Struttura della documentazione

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
| `DOC/` | questi documenti |
| `src/` | le funzioni: tutta la logica |
| `notebooks/` | il flusso dell'analisi, una domanda per sezione |
| `reports/` | il testo dei report, in Markdown |
| `out/` | report HTML, figure, numeri, log (si rigenera, fuori da git) |
| `data/` | la cache delle misure (si rigenera, fuori da git) |

Il dettaglio dei file è in [PROGETTO §4](2_PROGETTO.md#4-struttura-della-consegna).
