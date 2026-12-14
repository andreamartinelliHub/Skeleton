# Skeleton

Un comando per cominciare al meglio un nuovo progetto, partendo da una struttura di default scelta in base al task. Crea la cartella, il codice di partenza già funzionante, la documentazione in `DOC/` e il primo commit. Se richiesto, crea anche il repository su GitHub.

Questo README è anche in [README.html](README.html): più comodo nel browser, con un compositore del comando.

## Uso

Installa il comando una volta:

```bash
uv tool install --editable ~/Projects/Skeleton
```

Poi crea un progetto da qualsiasi cartella:

```bash
skeleton kind=library name=mio_progetto gh=private
```

Il progetto nasce in `<dest>/<name>`. Senza `dest`, accanto a Skeleton: con Skeleton in `~/Projects/Skeleton`, in `~/Projects/<name>`.

Senza installare nulla funziona anche dalla cartella di Skeleton: `python3 skeleton kind=… name=…`.

| argomento | valori | default |
|---|---|---|
| `kind` | `library`, `analysis`, `website` | obbligatorio |
| `name` | nome della cartella (e del repository): lettere, cifre, `-` e `_` | obbligatorio |
| `gh` | `private` o `public`: crea il repository su GitHub e fa il push | solo in locale |
| `dest` | dove creare la cartella | la cartella che contiene Skeleton, es. `~/Projects` |
| `dry` | `true`: mostra cosa farebbe, senza fare nulla | `false` |

Gli argomenti sono coppie `chiave=valore`, come in Hydra.

## I tipi di progetto

Ogni tipo è un progetto piccolo e vero. Il suo toy-example si prova in pochi minuti e non usa funzioni avanzate. La cartella `kinds/<kind>/` è già il progetto che verrà generato.

| kind | per | toy-example | si prova con |
|---|---|---|---|
| [`library`](kinds/library/README.md) | librerie Python versionate | una rete neurale contro la persistenza: chi prevede meglio il prossimo punto di una serie | `uv sync && uv run python -m <nome>` |
| [`analysis`](kinds/analysis/README.md) | analisi di dati, come i report per un cliente | quanto pesano i formati di file, cosa fa lo zip, RAM o disco; dai notebook a un report HTML | `uv sync && uv run python pipeline.py` |
| [`website`](kinds/website/README.md) | siti con frontend e backend | un sito che spiega come funzionano i siti | `python3 backend/server.py` |

Ogni kind ha:
- `README.md` e `README.html`: come è fatto e come si prova;
- `example.html`: cosa fa il toy-example, con i risultati di un'esecuzione vera;
- `DOC/`: la documentazione completa del toy-example.

Il progetto generato è una copia del kind, con il nome scelto al posto dei token (`__NAME__`, `__PACKAGE__`, …). In più ha `.skeleton.json` (tipo, versione e commit di Skeleton da cui è nato) e un repository git su `main` con il primo commit.

## Struttura

```
Skeleton/
├── README.md, README.html   questo file
├── DOC/                     la documentazione di Skeleton, come progetto a sé
├── kinds/                   i tipi di progetto
│   └── <kind>/              un progetto completo: è ciò che il comando copia
│       ├── README.md, README.html
│       ├── example.html     il toy-example spiegato, con risultati veri
│       ├── DOC/             la documentazione del toy-example
│       └── …                il codice: src/, notebooks/, backend/, …
├── skeleton/                il comando, solo libreria standard Python
│   ├── cli.py               gli argomenti chiave=valore
│   └── generate.py          copia il kind, completa DOC/, scrive .skeleton.json, fa il commit
├── template/DOC/            come deve essere strutturata una documentazione per essere efficace
├── tests/                   i test di Skeleton
└── pyproject.toml           versione e comando skeleton
```

**Aggiungere un tipo:** una cartella `kinds/<nuovo>/` con un progetto che funziona, il suo `README.md` e la sua `DOC/`, scritta seguendo `template/DOC/`. Ciò che il `.gitignore` del kind esclude non viene copiato. Un file del modello che manca nella `DOC/` del kind arriva da `template/DOC/`. Nel kind il `pyproject.toml` si chiama `pyproject.template.toml`, così un IDE come PyCharm non lo scambia per un progetto; il comando lo copia con il nome giusto.

**Sottocategorie: per ora no.** Un nuovo kind nasce quando il cuore del progetto è diverso, non per una variante: se due librerie divergono davvero, si aggiunge `library-minimal`.

## Test

Dalla cartella di Skeleton, solo con Python:

```bash
python3 -m unittest discover -s tests
```

30 test in meno di un secondo: argomenti, generazione dei tre kind, regole della documentazione e dei link, il server di `website`. Con `SKELETON_SLOW=1` davanti al comando girano anche i toy-example di `library` e `analysis` e il wheel: servono uv e alcuni minuti.

## Documentazione

- [`DOC/`](DOC/README.md) documenta Skeleton: chi lo usa parte dal [MANUALE](DOC/1_MANUALE.md), chi lo sviluppa dalla [DEV_ROADMAP](DOC/0_DEV_ROADMAP.md).
- [`template/DOC/`](template/DOC/README.md) è la versione di partenza della documentazione usata nei vari kind. Nel nuovo progetto arriva compilata per il toy-example; poi si compila o si completa in base alle necessità. Le regole con cui è scritta sono in [RATIONALE.md](template/DOC/RATIONALE.md). Una copia non compilata, da usare anche fuori da Skeleton, sta in `~/Projects/DOC`.
- **Versione:** in `pyproject.toml` e `skeleton/__init__.py`, più un tag `vX.Y.Z`. Ogni progetto la registra in `.skeleton.json`.
- **Git:** un ramo `main`, un commit per punto chiuso, messaggi di una riga in italiano `[ADD]: …`, `[MOD]: …`, `[DEL]: …`.
