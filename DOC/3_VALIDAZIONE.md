# Validazione

> **Per chi:** chi valuta · **Risponde a:** cosa è stato verificato, con che risultato, con quali limiti? · **Non contiene:** i prossimi passi (→ [DEV_ROADMAP §2](0_DEV_ROADMAP.md#2-prossimi-passi)), come si usa (→ [MANUALE](1_MANUALE.md))

Prova di riferimento del 2026-12-14, sul codice di Skeleton 0.3.0: Linux, CPU a 16 core, 29 GB di RAM, senza GPU; Python 3.14 per Skeleton, 3.12 per i progetti; uv 0.13 con la cache già piena; progetti generati in una cartella temporanea.

## 1. Verifiche

| # | obiettivo | requisito | metodo | esito |
|---|---|---|---|---|
| <a id="v1"></a>V1 | generazione di ogni kind | R1, R4 | `python3 skeleton kind=<kind> name=p_<kind> dest=<tmp>` per i tre kind | superata |
| <a id="v2"></a>V2 | contenuto dei progetti generati | R2 | ricerca di token, righe `> Guida` e segnaposto; lettura di `.skeleton.json` e `git log` | superata |
| <a id="v3"></a>V3 | toy-example `library` | R3, R4 | `uv sync`, `pytest`, training, multirun, ricerca | superata |
| <a id="v4"></a>V4 | toy-example `analysis` | R3, R4 | `uv sync`, pipeline due volte | superata |
| <a id="v5"></a>V5 | toy-example `website` | R3, R4 | server avviato, 10 richieste con `curl`, log | superata |
| <a id="v6"></a>V6 | errori e `dry=true` | R5 | 7 argomenti sbagliati, cartella esistente, `dry=true`, git senza identità | superata, con un limite (§4) |
| <a id="v7"></a>V7 | installazione come comando | R6 | `uv build --wheel`, poi `uvx --from <wheel> skeleton kind=library …`; comando installato con `--editable` | superata |
| <a id="v8"></a>V8 | nessun segreto | R7 | ricerca di token, password e chiavi nei file tracciati e in tutta la storia git | superata |
| <a id="v9"></a>V9 | `gh=` crea il repository | R8 | — | non verificata: creerebbe un repository vero |
| <a id="v10"></a>V10 | pagine HTML: `README.html` di Skeleton e di ogni kind, `example.html` di ogni kind | — | aperte nel browser a 1280 px e a 375 px; compositore del comando, grafici, richieste del sito | superata |
| <a id="v11"></a>V11 | test automatici | R1–R3, R5, R6 | `python3 -m unittest discover -s tests`; con `SKELETON_SLOW=1` anche `library`, `analysis` e il wheel | superata |

## 2. Risultati

### V1 · Generazione di ogni kind
- **Risultato:** 0,02 s per kind; 111 kB scritti per `library`, 86 per `analysis`, 74 per `website`, pagine html comprese. Ogni step stampa il suo tempo.
- **Si rigenera con:** `python3 skeleton kind=library name=prova dest=/tmp`

### V2 · Contenuto dei progetti generati
- **Risultato:** per i tre kind, zero token `__…__`, zero righe `> Guida`, zero segnaposto `<…>`. I 6 documenti principali vengono dal kind (`doc_from_kind` in `.skeleton.json`), gli allegati dal modello. Il titolo di `DOC/README.md` è il nome del progetto. Un solo commit su `main`.
- **Si rigenera con:** `grep -rIl '__[A-Z_]*__' <progetto> --exclude-dir=.git` (atteso: nulla)

### V3 · Toy-example `library`
- **Risultato:** `9 passed` in 7,9 s; training sul mix in 8,1 s, MSE 0,0037 contro 0,0057 della persistenza; multirun di 5 serie in 10,3 s, la rete perde solo sul cubo; ricerca da 10 prove in 10,3 s.
- **Si rigenera con:** i comandi del `DOC/1_MANUALE.md §5` del progetto. Il dettaglio è nella [VALIDAZIONE di library](../kinds/library/DOC/3_VALIDAZIONE.md).

### V4 · Toy-example `analysis`
- **Risultato:** pipeline in 51 s la prima volta, 5,8 s con la cache; report HTML da 100 kB con tre figure; parquet il formato più leggero, JSON il più pesante (7,6 volte).
- **Figura:** `out/01_file_formats.html` nel progetto.
- **Si rigenera con:** `uv run python pipeline.py`. Il dettaglio è nella [VALIDAZIONE di analysis](../kinds/analysis/DOC/3_VALIDAZIONE.md).

### V5 · Toy-example `website`
- **Risultato:** avvio senza dipendenze; file statici e 5 API corretti, 404 sull'indirizzo inesistente, contatore condiviso 0 → 1 → 2; 10 richieste, 10 righe di log.
- **Si rigenera con:** `python3 backend/server.py`. Il dettaglio è nella [VALIDAZIONE di website](../kinds/website/DOC/3_VALIDAZIONE.md).

### V6 · Errori e `dry=true`

| argomenti | messaggio | su disco |
|---|---|---|
| `kind=foo` | `kind must be one of: analysis, library, website` | nulla |
| `name=1x` | `name: letters, digits, '-' and '_', starting with a letter` | nulla |
| `name=class` | `'class' cannot become a Python package name` | nulla |
| `gh=team` | `gh must be private or public (omit it to stay local)` | nulla |
| senza `name` | `kind= and name= are required` | nulla |
| `colore=blu` | `unknown argument(s): colore` | nulla |
| cartella esistente | `<cartella> already exists` | nulla |
| `dry=true` | cosa copierebbe e dove | nulla |
| git senza `user.name` e `user.email` | `command failed: git commit …` con `Author identity unknown`, uscita 1 | **la cartella resta, senza commit** |

### V7 · Installazione come comando
- **Risultato:** il wheel contiene gli 8 file di `template/DOC/` e i 64 file di `kinds/` (24 sono le DOC dei kind, 6 le pagine `README.html` ed `example.html`), nessun file di questa `DOC/`, e `Author: Andrea Martinelli` nei metadati. Il comando installato dal wheel genera un progetto uguale; `skeleton_commit` vale `unknown`, perché il wheel non è un repository git. Senza `dest=` il progetto nasce accanto a Skeleton, sia con `python3 skeleton` sia con il comando installato con `--editable`; dal wheel, nella cartella corrente.
- **Si rigenera con:** `uv build --wheel -o /tmp/dist`, poi `uvx --from /tmp/dist/skeleton-*.whl skeleton kind=library name=w dest=/tmp`

### V8 · Nessun segreto
- **Risultato:** nessun token GitHub, password, chiave privata o API key nei file tracciati né nella storia. `.env` è nel `.gitignore` dei tre kind. Il token di `gh` sta nel portachiavi del sistema; git lo ottiene da `gh auth git-credential`, quindi non compare né nel remote né in `.git/config`.
- **Unico dato personale pubblico:** nome ed email di git nei commit, visibili perché il repository di Skeleton è pubblico.

### V10 · Pagine HTML
- **Risultato:** sette pagine, 143 kB in tutto; nessun errore in console e nessuno scorrimento orizzontale, né a 1280 px né a 375 px. Il compositore di `README.html` rifiuta `name=Class` (parola riservata), mette tra virgolette una `dest` con spazi e scrive il comando per provare il kind scelto.
- **Dati degli `example.html`:** un'esecuzione dei toy-example dello stesso giorno. Le MSE della rete e della persistenza coincidono con quelle stampate da `library` (0,0029–0,0098 la rete, 0,0056–0,0060 la persistenza); pesi e tempi dei formati sono la cache di misure di `analysis`; risposte e righe di log vengono da `website` avviato e interrogato con `curl`.
- **Si rigenera con:** i comandi di V3–V5; poi i numeri vanno riportati nella pagina.

### V11 · Test automatici
- **Risultato:** 30 test in 0,3 s, solo con la libreria standard. Ripetono V1, V2, V5, V6 e parte di V7: argomenti sbagliati, generazione dei tre kind (file, nomi, `DOC/` completa, nessun token o impalcatura residua, `.skeleton.json`, primo commit), regole di copia (`.gitignore`, `pyproject.template.toml`), `dest` di default, il server di `website` con risposte 200 e 404 e il suo log.
- **Regole della documentazione:** ogni `DOC/` ha i file e le sezioni del modello e lo stesso `RATIONALE.md`; il README di `DOC/` non rimanda fuori; nessun link rotto nei `.md` (ancore comprese) e negli `.html`; README ed `example.html` dei kind non si rimandano a vicenda; nessun `pyproject.toml` nei kind.
- **I test sanno fallire:** un `pyproject.toml` messo in un kind e un link rotto nel modello fanno fallire i due test giusti.
- **Lenti (`SKELETON_SLOW=1`):** 3 test in 68 s con la cache di uv già piena: `library` (`uv sync`, i suoi test, l'allenamento con il verdetto contro la persistenza), `analysis` (`uv sync` e la pipeline fino al report), il wheel (contenuto e un progetto generato con `uvx`).
- **Non coprono:** `gh=` (V9), le pagine nel browser (V10), i numeri scritti nelle DOC dei kind.
- **Si rigenera con:** `python3 -m unittest discover -s tests`, poi `SKELETON_SLOW=1 python3 -m unittest discover -s tests -k Slow`

## 3. Prestazioni

- **Generazione:** 0,01–0,02 s per progetto; 16 MB di RAM per l'intero comando.
- **Step più pesante:** git init e commit, 0,01 s.
- **Toy-example:** `library` 8 s (più 5,5 GB di dipendenze), `analysis` 51 s (6 s con la cache), `website` meno di 5 ms per richiesta.

## 4. Rischi e limiti

| rischio o limite | impatto | come si mitiga |
|---|---|---|
| `gh=` non verificato in automatico | medio | provarlo a mano con `gh=private` e un nome di prova, poi cancellare il repository |
| un errore di git o di `gh` lascia la cartella a metà | medio | per ora a mano ([MANUALE §8](1_MANUALE.md#8-problemi-frequenti)); una pulizia automatica è in [DEV_ROADMAP §2](0_DEV_ROADMAP.md#2-prossimi-passi) |
| provato solo su Linux, senza GPU, con la cache di uv già piena | medio | la prima installazione di `library` scarica alcuni GB: il tempo vero dipende dalla rete |
| i numeri nelle DOC dei kind invecchiano se cambiano il codice o le dipendenze | medio | rifare V3–V5 a ogni rilascio e aggiornare le DOC dei kind |
| i test non coprono `gh=` e le pagine nel browser | basso | V9 e V10 a mano prima di un rilascio |

## 5. Conclusioni

- Skeleton genera i tre blueprint in centesimi di secondo, con codice, documentazione completa del toy-example e primo commit; i tre toy-example funzionano subito.
- Si può usare ora per progetti in locale e con `gh=private`, sapendo che `gh=` non è stato provato in questa prova.
- Le verifiche V1, V2, V5, V6 e il wheel si ripetono con i test automatici ([V11](#v11)); `gh=` e le pagine nel browser restano a mano.
