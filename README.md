# Skeleton

Cartella di riferimento per cominciare un nuovo progetto nel modo più veloce: un comando crea la cartella, il codice di partenza già funzionante, la documentazione in `DOC/` e il primo commit. Se richiesto, anche il repository su GitHub.

## Uso

Dalla cartella di Skeleton, senza installare nulla:

```bash
python3 skeleton kind=library name=dsipts3 gh=private
```

Oppure installato una volta come comando, da usare ovunque:

```bash
uv tool install --editable ~/personal/Skeleton
```

```bash
skeleton kind=analysis name=report_vendite dest=~/FBK
```

| argomento | valori | default |
|---|---|---|
| `kind` | `library`, `analysis`, `website` | obbligatorio |
| `name` | nome della cartella (e del repository) | obbligatorio |
| `gh` | `private` o `public`: crea il repository su GitHub e fa il push | solo in locale |
| `dest` | dove creare la cartella | la cartella corrente |
| `dry` | `true`: mostra cosa farebbe, senza fare nulla | `false` |

Gli argomenti sono coppie `chiave=valore`, come in Hydra: il comando si legge come i progetti che crea.

## I tipi di progetto

Ogni tipo ha un esempio minimo che si esegue in pochi minuti e mostra il cuore di quel tipo di progetto.

| kind | per | esempio di partenza | si prova con |
|---|---|---|---|
| `library` | librerie Python versionate | rete neurale a 3 livelli (torch, Lightning) che prevede serie sintetiche (lineare, seno, coseno, cubo, mix); Hydra e OmegaConf per la configurazione, Optuna per gli iperparametri; design pattern dichiarati (Registry, Strategy, Template Method, Facade) | `uv sync && uv run python -m <nome>` |
| `analysis` | analisi di dati, come i report per un cliente | quali formati di file usiamo, perché sono nati, quanto pesano, cosa fa lo zip, RAM o disco; funzioni in `.py`, flusso nei notebook, testo in `.md`, report in `.html` | `uv sync && uv run python pipeline.py` |
| `website` | siti con frontend e backend | un sito che spiega come funzionano i siti: richieste, risposte, statico e dinamico, stato sul server | `python3 backend/server.py` |

Ogni progetto generato contiene:
- il codice del tipo scelto, con tempo e spazio di ogni step registrati in un log;
- `DOC/`, con le sezioni di manuale e progetto già compilate per quel tipo;
- `.skeleton.json`: tipo e versione di Skeleton da cui è nato;
- un repository git su `main` con il primo commit.

## Versioni e sottocategorie

- **Versione di Skeleton**: `pyproject.toml` e `skeleton/__init__.py`, più un tag git `vX.Y.Z`. Ogni progetto la registra in `.skeleton.json`: si sa sempre da quale modello è nato.
- **Sottocategorie: per ora no.** Un nuovo `kind` nasce quando il cuore del progetto è diverso, non per una variante di libreria. Se due progetti dello stesso tipo divergono davvero (es. una libreria senza deep learning), si aggiunge un `kind` nuovo, es. `library-minimal`.

## Struttura

```
Skeleton/
├── README.md          questo file
├── DOC/               il modello della documentazione, copiato in ogni progetto
├── skeleton/          il comando (solo libreria standard Python)
│   ├── cli.py         gli argomenti chiave=valore
│   └── generate.py    la pipeline: file, DOC, .skeleton.json, git, GitHub
└── kinds/
    └── <kind>/
        ├── files/     i file del progetto; __NAME__ e __PACKAGE__ diventano il nome scelto
        └── snippets/  le sezioni di DOC compilate per questo tipo
```

**Aggiungere un tipo:** una cartella `kinds/<nuovo>/files/` con un esempio che funziona, e i file di `snippets/` per le sezioni di `DOC` segnate con `<!-- skeleton:nome -->` (`install`, `quickstart`, `usage`, `system`, `structure`, `git`). Le sezioni senza snippet restano quelle del modello.

## Documentazione e regole

- Il modello della documentazione e il suo rationale sono in [`DOC/README.md`](DOC/README.md).
- Strategia git di Skeleton: un ramo `main`, un commit per punto chiuso, messaggi di una riga in italiano `[ADD]: …`, `[MOD]: …`, `[DEL]: …`, un tag `vX.Y.Z` per ogni versione.
