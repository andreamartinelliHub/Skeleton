# Progetto

> **Per chi:** chi valuta · **Risponde a:** quale problema risolve, con quali requisiti, come è costruita la soluzione? · **Non contiene:** il registro delle decisioni (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), i termini (→ [GLOSSARIO](GLOSSARIO.md)), gli esiti (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Il caso d'uso

- **Problema:** cominciare un progetto costa ore di impalcatura (ambiente, struttura delle cartelle, misure, documentazione, git), e ogni progetto finisce organizzato in modo diverso.
- **Chi lo usa:** chi apre un progetto nuovo: una libreria Python, un'analisi per un cliente, un sito.
- **Scenario:** arriva la richiesta di un'analisi. `skeleton kind=analysis name=report_vendite dest=~/FBK gh=private` crea la cartella, il repository privato e il primo commit. Dopo `uv sync` la pipeline d'esempio gira e produce il suo report; `DOC/` descrive quell'esempio. Si sostituisce l'esempio con il lavoro vero tenendo struttura, misure e documentazione.
- **Domande a cui risponde:**
  - che struttura deve avere un progetto di questo tipo?
  - come si installa, si lancia e si verifica?
  - dove vanno codice, dati, output e documentazione?
  - come si misurano tempo e spazio di ogni step?
  - come si versiona, e con quale strategia git?

## 2. Requisiti

| # | requisito | criterio di accettazione | verifica |
|---|---|---|---|
| R1 | un comando crea il progetto completo | cartella, codice, `DOC/`, `.skeleton.json`, un commit su `main`; meno di 1 s | [V1](3_VALIDAZIONE.md#v1), [V11](3_VALIDAZIONE.md#v11) |
| R2 | la documentazione generata descrive il toy-example | i 6 documenti principali vengono dal kind; zero token, righe `> Guida` e segnaposto `<…>` residui | [V2](3_VALIDAZIONE.md#v2), [V11](3_VALIDAZIONE.md#v11) |
| R3 | ogni toy-example funziona subito dopo la generazione | test e avvio rapido senza modifiche, in pochi minuti dopo l'installazione | [V3](3_VALIDAZIONE.md#v3), [V4](3_VALIDAZIONE.md#v4), [V5](3_VALIDAZIONE.md#v5), [V11](3_VALIDAZIONE.md#v11) |
| R4 | ogni step registra tempo e spazio | il comando stampa il tempo di ogni step; ogni toy-example scrive il suo log | [V1](3_VALIDAZIONE.md#v1), [V3](3_VALIDAZIONE.md#v3)–[V5](3_VALIDAZIONE.md#v5) |
| R5 | gli errori si fermano prima di scrivere | argomenti sbagliati o cartella esistente: un messaggio e nulla su disco; `dry=true` non scrive | [V6](3_VALIDAZIONE.md#v6), [V11](3_VALIDAZIONE.md#v11) |
| R6 | funziona anche installato come comando | il wheel contiene modello e blueprint e genera lo stesso progetto | [V7](3_VALIDAZIONE.md#v7), [V11](3_VALIDAZIONE.md#v11) |
| R7 | nessun segreto nel repository o nei progetti | nessun token, password o chiave nei file e nella storia; `.env` ignorato in ogni kind | [V8](3_VALIDAZIONE.md#v8) |
| R8 | `gh=` crea il repository nell'account di chi lo usa | repository creato con la visibilità scelta, `origin` impostato, push fatto | [V9](3_VALIDAZIONE.md#v9) |

## 3. Il sistema

```
kind + name → controlli → 1. copia del kind → 2. DOC completata dal modello → 3. .skeleton.json → 4. git init e commit → 5. (gh=) repository e push → progetto
```

Tempo dal terminale della prova di riferimento ([VALIDAZIONE §3](3_VALIDAZIONE.md#3-prestazioni)); lo spazio è ciò che lo step scrive.

| step | input | output | tempo | spazio |
|---|---|---|---|---|
| controlli | argomenti | errore, o via libera | istantaneo | — |
| 1. copia del kind | `kinds/<kind>/` tranne ciò che esclude il suo `.gitignore`, token | codice, `DOC/` del kind, README e `example.html` | meno di 0,005 s | 74–111 kB |
| 2. DOC | `template/DOC/` per i file che la `DOC/` del kind non ha | `DOC/` completa | meno di 0,005 s | 0 kB oggi: i kind hanno già tutto |
| 3. `.skeleton.json` | kind, versione, commit di Skeleton | `.skeleton.json` | meno di 0,005 s | 0,3 kB |
| 4. git | la cartella | `.git/`, un commit su `main` | 0,01 s | — |
| 5. GitHub | `gh` loggato | repository e push | non misurato | — |

**I token.** Nei percorsi e nei file di testo dei kind, `__NAME__` diventa il nome, `__PACKAGE__` il nome importabile da Python, `__DATE__` la data, `__AUTHOR__` il `user.name` di git, `__KIND__` e `__SKELETON_VERSION__` il kind e la versione.

**I blueprint e i loro toy-example.** La pipeline di ogni toy-example è nel `2_PROGETTO.md §3` della sua `DOC/`.

| kind | pipeline del toy-example | tempo | spazio | dettaglio |
|---|---|---|---|---|
| `library` | config → dati → finestre → rete → Trainer → errore contro persistenza | 8 s | 0,9 GB di RAM; `.venv/` 5,5 GB | [kinds/library/DOC](../kinds/library/DOC/2_PROGETTO.md#3-il-sistema) |
| `analysis` | funzioni → notebook → figure e numeri → report HTML | 51 s; 6 s con la cache | 0,6 GB di RAM; `.venv/` 0,6 GB | [kinds/analysis/DOC](../kinds/analysis/DOC/2_PROGETTO.md#3-il-sistema) |
| `website` | browser → server → file statico, o `api.py` → JSON | meno di 5 ms per richiesta | nessuna dipendenza | [kinds/website/DOC](../kinds/website/DOC/2_PROGETTO.md#3-il-sistema) |

## 4. Struttura della consegna

| file o cartella | ruolo |
|---|---|
| `README.md` | ingresso del repository: uso, tipi, struttura |
| `README.html` | lo stesso README da leggere nel browser, con il compositore del comando |
| `DOC/` | questa documentazione |
| `skeleton/cli.py` | gli argomenti `chiave=valore` e i loro controlli |
| `skeleton/generate.py` | la pipeline di generazione |
| `skeleton/__main__.py` | l'avvio con `python3 skeleton`, senza installare |
| `kinds/<kind>/` | un progetto completo, con i token: è ciò che il comando copia; `pyproject.template.toml` diventa `pyproject.toml` |
| `kinds/<kind>/DOC/` | la documentazione del toy-example |
| `kinds/<kind>/README.md`, `README.html` | l'ingresso del progetto, in markdown e da leggere nel browser |
| `kinds/<kind>/example.html` | il toy-example spiegato, con i risultati di un'esecuzione vera |
| `template/DOC/` | il modello della documentazione: struttura, guida, segnaposto |
| `tests/` | i test automatici: comando, generazione, regole della documentazione, toy-example |
| `template/DOC/RATIONALE.md` | le regole con cui è scritta ogni documentazione, per macro argomenti |
| `pyproject.toml` | versione, autore, comando `skeleton`; mette `template/` e `kinds/` nel wheel |

## 5. Scelte di fondo

- [P1](0_DEV_ROADMAP.md#p1): un blueprint per ogni tipo di progetto con un cuore diverso, niente sottocategorie.
- [P2](0_DEV_ROADMAP.md#p2): ogni blueprint ha un toy-example che funziona subito.
- [P3](0_DEV_ROADMAP.md#p3): la documentazione di un progetto generato descrive il suo toy-example.
- [S1](0_DEV_ROADMAP.md#s1): un comando senza dipendenze, con argomenti `chiave=valore`.
- [S3](0_DEV_ROADMAP.md#s3): il modello in `template/DOC/`, la DOC del kind sopra il modello, la DOC di Skeleton a parte.
