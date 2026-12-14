# Glossario

> **Per chi:** tutti · **Risponde a:** cosa significano i termini?

## Skeleton

| termine | definizione |
|---|---|
| blueprint, kind | un tipo di progetto che Skeleton sa creare: `library`, `analysis`, `website`; è la cartella `kinds/<kind>/` |
| toy-example | l'esempio di partenza di un blueprint: piccolo, vero, eseguibile subito; mostra il cuore del tipo e si sostituisce con il lavoro vero |
| progetto generato | la cartella creata da `skeleton kind=… name=…` |
| modello della documentazione | `template/DOC/`: la struttura dei documenti con la guida di ogni sezione e i segnaposto, senza contenuto |
| DOC del kind | `kinds/<kind>/DOC/`: la documentazione completa del toy-example, copiata in ogni progetto di quel tipo |
| token | una parola come `__NAME__` nei file di un kind, sostituita con un valore alla generazione |
| `.skeleton.json` | il file che dice da quale kind, versione e commit di Skeleton è nato un progetto |
| dry run | `dry=true`: mostra cosa farebbe il comando, senza scrivere nulla |
| installazione editable | `uv tool install --editable`: il comando usa i file della cartella di Skeleton, così le modifiche valgono subito |
| wheel | il pacchetto installabile di Skeleton; contiene il comando, `template/` e `kinds/` |

## Documentazione

| termine | definizione |
|---|---|
| riga `> Guida` | nel modello, dice cosa scrivere in una sezione; si toglie nel documento finale |
| segnaposto | nel modello, una parte tra `< >` da sostituire con il contenuto vero |
| riga d'identità | in testa a ogni documento: *Per chi · Risponde a · Non contiene* |
| decisione P, S | P riguarda il problema (dati, dominio), S la soluzione (codice, struttura, strumenti); ognuna ha ipotesi, tesi, dimostrazione e conseguenze |
| allegato | un file secondario in `allegati/`, con il dettaglio che appesantirebbe una sezione |
| rimando | un link a un altro documento, nella forma `[MANUALE §3](1_MANUALE.md#3-installazione)` |

## Git e GitHub

| termine | definizione |
|---|---|
| `gh` | il GitHub CLI: crea repository e fa il login a GitHub dalla riga di comando |
| keyring | il portachiavi del sistema operativo, dove `gh` tiene il token di accesso |
| credential helper | il programma a cui git chiede le credenziali; qui è `gh auth git-credential` |
| remote, `origin` | l'indirizzo del repository su GitHub a cui il progetto fa push |
| indirizzo noreply | un'email fornita da GitHub per firmare i commit senza mostrare quella vera |
| tag | un nome fisso su un commit, es. `v0.2.0`, per ritrovare una versione |

## Misure

| termine | definizione |
|---|---|
| step | un passo della pipeline con un nome, misurato da solo |
| tempo e spazio | per ogni step: quanto dura, quanta memoria usa, quanto scrive su disco |
| log | il file in cui un toy-example scrive una riga per step: `runs/steps.jsonl`, `out/steps.jsonl`, `logs/requests.jsonl` |
