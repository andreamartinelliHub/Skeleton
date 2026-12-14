# Manuale

> **Per chi:** chi usa · **Risponde a:** a cosa serve, come si installa, si usa e si mantiene? · **Non contiene:** perché è fatto così (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), come è stato verificato (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. A cosa serve

- **Cosa fa:** con un comando crea la cartella di un progetto nuovo con il codice di partenza del tipo scelto, un toy-example che funziona subito, la documentazione `DOC/` già scritta per quel toy-example, `.skeleton.json` e il primo commit su `main`. Con `gh=` crea anche il repository su GitHub e fa il push.
- **Per chi:** chi comincia un progetto e vuole partire da una struttura provata invece che da una cartella vuota.
- **Cosa non fa:** non installa le dipendenze del progetto (lo fa `uv sync` dentro il progetto); non aggiorna i progetti già creati quando Skeleton cambia; non sovrascrive cartelle esistenti; non gestisce credenziali (le tiene il GitHub CLI).

**I blueprint**

| kind | per | il toy-example | si prova con | tempo |
|---|---|---|---|---|
| `library` | librerie Python versionate | una rete a 3 livelli (torch, Lightning) prevede serie sintetiche e si confronta con la persistenza; Hydra per la configurazione, Optuna per gli iperparametri | `uv sync && uv run python -m <nome>` | 8 s, più l'installazione di torch |
| `analysis` | analisi di dati, come i report per un cliente | quali formati di file usiamo, quanto pesano, cosa fa lo zip, RAM o disco; funzioni in `.py`, flusso nei notebook, report in `.html` | `uv sync && uv run python pipeline.py` | 51 s, 6 s con la cache |
| `website` | siti con frontend e backend | un sito che spiega come funzionano i siti: richieste, risposte, statico e dinamico, stato sul server | `python3 backend/server.py` | immediato |

Ogni progetto generato ha in `DOC/` la documentazione completa del suo toy-example, con i numeri misurati. Quando l'esempio lascia il posto al lavoro vero, la si riscrive sezione per sezione.

Ogni kind è già il progetto che genera: `kinds/<kind>/` ha il codice, la `DOC/`, `README.md` e `README.html`, e `example.html`, il toy-example spiegato con i risultati di un'esecuzione vera. Si guardano prima di generare: [library](../kinds/library/example.html), [analysis](../kinds/analysis/example.html), [website](../kinds/website/example.html). Il [README.html](../README.html) di Skeleton ha anche un compositore del comando.

## 2. Cosa ti serve

| cosa | dettaglio |
|---|---|
| sistema | Linux o macOS (provato su Linux); Python 3.12 o più recente; git con `user.name` e `user.email` impostati |
| strumenti | [uv](https://docs.astral.sh/uv/) per installare il comando e per i progetti `library` e `analysis`; il [GitHub CLI](https://cli.github.com/) (`gh`) solo per `gh=` |
| dati | nessuno: ogni toy-example genera i propri |
| accessi | solo per `gh=`: `gh auth login` una volta. Il token resta nel portachiavi del sistema; Skeleton non lo legge e non lo salva |
| spazio su disco | Skeleton: meno di 1 MB. Un progetto appena generato: 74–111 kB. Dopo `uv sync`: 5,5 GB per `library` (torch), 0,6 GB per `analysis`, nulla per `website` |
| tempo | generare un progetto: meno di 0,1 s. Installare le dipendenze: qualche minuto la prima volta, pochi secondi dopo |

**Dove finisce il repository con `gh=`.** Nell'account con cui è fatto `gh auth login` su quella macchina. Chi scarica Skeleton e lo usa crea repository nel proprio account, mai in quello di chi mantiene Skeleton. Il progetto generato non ha remote finché `gh=` non lo crea.

**Cosa diventa pubblico con `gh=public`.** Tutto ciò che è nel primo commit, compresi il nome e l'email di git dell'autore. Se l'email non deve comparire, usa l'indirizzo noreply di GitHub (impostazioni di GitHub, sezione Emails) come `user.email`.

## 3. Installazione

1. Scarica Skeleton, se non c'è già.
   ```bash
   git clone https://github.com/andreamartinelliHub/Skeleton.git ~/Projects/Skeleton
   ```
   Risultato atteso: la cartella `~/Projects/Skeleton` esiste.
2. Controlla Python.
   ```bash
   python3 --version
   ```
   Risultato atteso: `Python 3.12` o superiore.
3. Controlla che git sappia chi sei: serve per il primo commit.
   ```bash
   git config --global user.name
   ```
   Risultato atteso: un nome. Se è vuoto: `git config --global user.name "Nome Cognome"` e lo stesso per `user.email`.
4. Installa il comando, una volta.
   ```bash
   uv tool install --editable ~/Projects/Skeleton
   ```
   Risultato atteso: `skeleton --help` stampa l'uso. Con `--editable` le modifiche a Skeleton valgono subito, e ogni progetto registra il commit di Skeleton da cui nasce.

Senza installare nulla funziona anche dalla cartella di Skeleton: `python3 skeleton kind=… name=…`.

## 4. Avvio rapido

Il toy-example più veloce è il sito, che non ha dipendenze.

```bash
skeleton kind=website name=prova dest=/tmp
```

```bash
python3 /tmp/prova/backend/server.py
```

Apri http://localhost:8000: la pagina spiega come funziona un sito, e i pulsanti della sezione 3 parlano con il server. Leggi `/tmp/prova/DOC/README.md` per la sua documentazione.

## 5. Uso passo per passo

| # | operazione | comando | tempo e spazio attesi |
|---|---|---|---|
| 5.1 | vedere cosa farebbe | `skeleton kind=library name=x dry=true` | istantaneo; nulla su disco |
| 5.2 | creare un progetto in locale | `skeleton kind=<kind> name=<nome> dest=<cartella>` | meno di 0,1 s; 74–111 kB |
| 5.3 | creare anche il repository GitHub | `skeleton kind=<kind> name=<nome> gh=private` | qualche secondo, dipende dalla rete |
| 5.4 | provare il toy-example | il comando del kind in [§1](#1-a-cosa-serve) | vedi [§1](#1-a-cosa-serve) |
| 5.5 | sapere da dove viene un progetto | `cat <progetto>/.skeleton.json` | — |
| 5.6 | usare solo la documentazione, in un progetto qualunque | `cp -r ~/Projects/DOC <progetto>/DOC` | istantaneo; 15 kB |

### 5.1 Vedere cosa farebbe
- **Scopo:** controllare cartella, kind e GitHub prima di creare qualcosa.
- **Comando:** `dry=true` in fondo a qualunque comando.
- **Scrive:** niente; stampa cosa copierebbe e dove.

### 5.2 Creare un progetto in locale
- **Scopo:** il progetto nuovo, con il primo commit su `main`.
- **Comando:** `skeleton kind=<kind> name=<nome>`; `dest=` sceglie dove. Senza `dest=` il progetto nasce accanto a Skeleton (es. `~/Projects/<nome>`); installato da un wheel, nella cartella corrente.
- **Legge:** `kinds/<kind>/`, tranne ciò che esclude il suo `.gitignore`; `template/DOC/` per i file che mancano nella `DOC/` del kind.
- **Scrive:** `<dest>/<nome>/` con il codice, `DOC/`, `README.md`, `README.html`, `example.html`, `.skeleton.json` e `.git/`.
- **Tempo e spazio attesi:** 0,02 s; 74–111 kB.

### 5.3 Creare anche il repository GitHub
- **Scopo:** il progetto già pubblicato, privato o pubblico.
- **Comando:** `gh=private` o `gh=public`.
- **Scrive:** il repository `<nome>` nell'account di `gh`, con `origin` e il primo push.

### 5.4 Provare il toy-example
- **Scopo:** vedere funzionare il blueprint prima di cambiarlo.
- **Comando:** quello della tabella in [§1](#1-a-cosa-serve), dalla cartella del progetto. Il dettaglio è nel `DOC/1_MANUALE.md` del progetto.

### 5.5 Sapere da dove viene un progetto
- **Scopo:** confrontare un progetto con il blueprint da cui è nato.
- **Legge:** `.skeleton.json`: kind, versione e commit di Skeleton, data, file di `DOC/` che vengono dal kind.

### 5.6 Usare solo la documentazione
- **Scopo:** la struttura di `DOC/` in un progetto non generato da Skeleton.
- **Comando:** `cp -r ~/Projects/DOC <progetto>/DOC`. In `~/Projects/DOC` c'è il modello non compilato, con la guida di ogni sezione; si compila e si tolgono le righe `> Guida` e le parti tra `< >`.

## 6. Leggere i risultati

| output | cosa contiene | come si legge |
|---|---|---|
| il terminale | una riga `✓` per step con il suo tempo, poi il totale e i kB scritti | uno step senza `✓` seguito da `command failed:` è quello fallito |
| `<nome>/` | il progetto: codice, `DOC/`, `.gitignore`, `README.md` | si comincia dal `README.md` |
| `<nome>/DOC/` | la documentazione del toy-example, compilata | `DOC/README.md` dice da dove partire |
| `<nome>/.skeleton.json` | `kind`, `skeleton_version`, `skeleton_commit`, `created`, `doc_from_kind` | `skeleton_commit: unknown` vuol dire Skeleton installato senza `--editable` |
| `git log` nel progetto | un commit: `[ADD]: Scheletro del progetto generato con Skeleton (kind=…)` | la storia del progetto parte da qui |

## 7. Configurazione

Gli argomenti sono coppie `chiave=valore`, come gli override di Hydra.

| parametro | dove | default | effetto |
|---|---|---|---|
| `kind` | riga di comando | obbligatorio | il blueprint: `library`, `analysis`, `website` |
| `name` | riga di comando | obbligatorio | nome della cartella e del repository; lettere, cifre, `-` e `_`, inizia con una lettera |
| `dest` | riga di comando | la cartella che contiene Skeleton, es. `~/Projects`; dal wheel, la cartella corrente | dove creare la cartella: il progetto nasce in `<dest>/<name>` |
| `gh` | riga di comando | solo in locale | `private` o `public`: crea il repository su GitHub e fa il push |
| `dry` | riga di comando | `false` | `true`: mostra cosa farebbe, senza fare nulla |

## 8. Problemi frequenti

| sintomo | causa | soluzione |
|---|---|---|
| `<cartella> already exists` | la cartella c'è già, magari da un tentativo fallito | un altro `name` o `dest`, oppure cancellala se è un tentativo fallito |
| `command failed: git commit …` con `Author identity unknown` | git non sa chi sei | imposta `user.name` e `user.email` ([§3](#3-installazione)), cancella la cartella a metà e rilancia |
| `command failed: gh repo create …` | il repository esiste già su GitHub, `gh` non è loggato o manca la rete | il progetto locale è già fatto: dalla sua cartella `gh repo create <nome> --private --source . --remote origin --push` |
| `gh= needs the GitHub CLI (gh), logged in` | `gh` non è installato | installa il GitHub CLI e fai `gh auth login` |
| `kind must be one of: …` | kind sbagliato | uno di quelli elencati |
| `name: letters, digits, '-' and '_', starting with a letter` | il nome ha spazi o punti, o comincia con una cifra | cambia nome |
| `'class' cannot become a Python package name` | il nome è una parola riservata di Python | cambia nome |
| `unknown argument(s): …` o `argument '…' is not key=value` | un argomento scritto male | `skeleton --help` |
| `skeleton_commit: unknown` in `.skeleton.json` | Skeleton è installato senza `--editable` | reinstalla con `uv tool install --editable` |

## 9. Manutenzione

- **Aggiornare Skeleton:** `git -C ~/Projects/Skeleton pull`. Con l'installazione `--editable` vale subito.
- **Progetti già creati:** non cambiano. `.skeleton.json` dice da quale commit sono nati; per vedere cosa è cambiato da allora in un blueprint: `git -C ~/Projects/Skeleton diff <commit> -- kinds/<kind>`.
- **Aggiornare `~/Projects/DOC`:** dopo ogni modifica al modello, sostituire la copia: `rm -rf ~/Projects/DOC && cp -r ~/Projects/Skeleton/template/DOC ~/Projects/DOC`. Così sparisce anche un file tolto dal modello.
- **Controllare che Skeleton funzioni:** `python3 -m unittest discover -s tests` dalla cartella di Skeleton, in meno di un secondo. Con `SKELETON_SLOW=1` davanti anche i toy-example di `library` e `analysis` e il wheel, in alcuni minuti.
- **Controllare tempo e spazio:** il terminale stampa ogni step; i toy-example hanno ciascuno il proprio log.
- **Chi contattare:** Andrea Martinelli.

## 10. Versione

Versione **v0.3.1** del **2026-12-14**: il comando `skeleton` con tre blueprint, ognuno un progetto completo con la documentazione del suo toy-example, e i test automatici di Skeleton. Cosa cambia da una versione all'altra è nella [DEV_ROADMAP §6](0_DEV_ROADMAP.md#6-storia).
