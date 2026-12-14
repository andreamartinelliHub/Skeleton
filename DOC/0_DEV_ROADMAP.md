# Roadmap per chi sviluppa

> **Per chi:** chi mantiene o sviluppa · **Risponde a:** da dove viene, dove è, dove va, perché è fatto così? · **Non contiene:** istruzioni d'uso (→ [MANUALE](1_MANUALE.md)), esiti delle verifiche (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Stato

Versione **v0.2.0** del **2026-12-11**, più le modifiche in corso del 2026-12-14 ([§6](#6-storia)).

| componente | stato | nota |
|---|---|---|
| comando `skeleton` | fatto | argomenti `chiave=valore`, controlli prima di scrivere, `dry=true` |
| pipeline di generazione | fatto | 5 step, ognuno con il suo tempo |
| blueprint `library` | fatto | rete a 3 livelli, Hydra, Lightning, Optuna; 9 test; DOC del toy-example |
| blueprint `analysis` | fatto | formati di file; pipeline di notebook, report HTML; DOC del toy-example |
| blueprint `website` | fatto | sito che spiega i siti, senza dipendenze; DOC del toy-example |
| modello della documentazione | fatto | `template/DOC/`, anche in `~/Projects/DOC` per i progetti non generati |
| installazione come comando | fatto | `uv tool install --editable`; wheel verificato |
| `gh=` | parziale | scritto, non verificato in automatico |
| test automatici di Skeleton | da fare | oggi le verifiche sono a mano ([VALIDAZIONE](3_VALIDAZIONE.md)) |
| tag di versione | da fare | nessun tag `vX.Y.Z` nel repository |

## 2. Prossimi passi

| priorità | cosa | perché | dipende da | decisione |
|---|---|---|---|---|
| 1 | rilasciare v0.3.0: versione in `pyproject.toml` e `skeleton/__init__.py`, tag `v0.3.0` (e `v0.2.0` sul commit `e9cbef3`) | i progetti generati oggi registrano `0.2.0` ma hanno una DOC diversa | — | [S4](#s4) |
| 2 | test di Skeleton: genera ogni kind in una cartella temporanea, controlla token e segnaposto, avvia `website` e i test di `library` | le verifiche di oggi si ripetono a mano a ogni modifica | — | [P2](#p2) |
| 3 | se uno step fallisce, cancellare la cartella creata | oggi un errore di git o di `gh` lascia una cartella a metà, e il rilancio dice `already exists` | — | [S1](#s1) |
| 4 | con `gh=public`, avvisare se `user.email` non è un indirizzo noreply | l'email di lavoro finirebbe nella storia pubblica | — | — |
| 5 | un controllo che i titoli delle DOC dei kind seguano il modello | se il modello cambia, le DOC dei kind restano indietro senza avvisare | 2 | [S3](#s3) |
| 6 | da decidere: aggiornare un progetto già generato a partire dal commit in `.skeleton.json` | oggi le novità dei blueprint non arrivano ai progetti esistenti | 1 | [S4](#s4) |

## 3. Decisioni di fondo

P = problema (dati, dominio) · S = soluzione (codice, struttura, strumenti).

| # | decisione | stato |
|---|---|---|
| [P1](#p1) | un blueprint per ogni tipo di progetto con un cuore diverso, niente sottocategorie | valida |
| [P2](#p2) | ogni blueprint ha un toy-example che funziona subito | valida |
| [P3](#p3) | la documentazione di un progetto generato descrive il suo toy-example | valida |
| [S1](#s1) | un comando senza dipendenze, con argomenti `chiave=valore` | valida |
| [S2](#s2) | token nei file al posto di un motore di template | valida |
| [S3](#s3) | il modello in `template/DOC/`, la DOC del kind sopra il modello, la DOC di Skeleton a parte | valida |
| [S4](#s4) | ogni progetto sa da dove viene: `.skeleton.json` | valida |
| [S8](#s8) | ogni kind è il progetto che genera, con README in markdown e in html ed `example.html` | valida |
| S5 | tempo e spazio di ogni step: il comando stampa i tempi, ogni toy-example ha il suo log | valida |
| S6 | i progetti generati sono autonomi: nessuna dipendenza da Skeleton, `track.py` copiato in ogni kind che lo usa | valida |
| S7 | la strategia git dipende dal kind: rami e pull request per `library`, un ramo solo per gli altri | valida |

<a id="p1"></a>
### P1 · Un blueprint per ogni tipo di progetto con un cuore diverso · 2026-12-11 · valida
- **Ipotesi:** i progetti nuovi sono di tre tipi ricorrenti: librerie Python versionate, analisi di dati per un cliente, siti con frontend e backend. Le varianti di uno stesso tipo condividono quasi tutto.
- **Tesi:** un `kind` per tipo. Un kind nuovo nasce solo quando il cuore del progetto è diverso, non per una variante: se due librerie divergono davvero (es. senza deep learning), si aggiunge `library-minimal`.
- **Dimostrazione:** `kinds/` con tre cartelle; il README di Skeleton, sezione "Versioni e sottocategorie".
- **Conseguenze:** pochi blueprint da tenere vivi; ognuno è completo e si prova da solo.

<a id="p2"></a>
### P2 · Ogni blueprint ha un toy-example che funziona subito · 2026-12-11 · valida
- **Ipotesi:** un modello vuoto non mostra come si usa la struttura; un esempio piccolo e vero mostra il cuore del tipo e prova che tutto funziona insieme.
- **Tesi:** ogni kind contiene un esempio minimo, sul tema del tipo, che gira subito dopo la generazione: una previsione di serie, un report sui formati di file, un sito che spiega i siti. Si sostituisce con il lavoro vero tenendo la struttura.
- **Dimostrazione:** [VALIDAZIONE V3–V5](3_VALIDAZIONE.md#v3).
- **Conseguenze:** ogni modifica a un kind si prova generando un progetto e facendo girare l'esempio ([§5](#5-come-si-sviluppa)).

<a id="p3"></a>
### P3 · La documentazione di un progetto generato descrive il suo toy-example · 2026-12-14 · valida
- **Ipotesi:** un progetto appena nato con la documentazione piena di segnaposto non mostra come la si compila, e la si rimanda. Con gli snippet erano compilate solo 5–6 sezioni su circa 30.
- **Tesi:** ogni kind ha la sua `DOC/` completa, scritta per il toy-example, con i numeri misurati: è il primo esempio di documentazione compilata, e il punto da cui la si riscrive.
- **Dimostrazione:** [VALIDAZIONE V2](3_VALIDAZIONE.md#v2): nessun segnaposto e nessuna riga di guida nei progetti generati.
- **Conseguenze:** la DOC di un kind va aggiornata quando cambiano il suo codice o i suoi numeri. Il modello vuoto resta per i progetti non generati.

<a id="s1"></a>
### S1 · Un comando senza dipendenze, con argomenti `chiave=valore` · 2026-12-11 · valida
- **Ipotesi:** Skeleton deve funzionare su una macchina appena configurata, prima di qualunque ambiente virtuale. I progetti `library` usano Hydra.
- **Tesi:** solo la libreria standard di Python; argomenti `chiave=valore` come gli override di Hydra; si usa con `python3 skeleton` dalla cartella o installato con `uv tool install`.
- **Dimostrazione:** `pyproject.toml` (`dependencies = []`); [VALIDAZIONE V1, V7](3_VALIDAZIONE.md#v1).
- **Conseguenze:** i controlli sugli argomenti sono scritti a mano in `cli.py` e `generate.py`; ogni errore si ferma prima di scrivere, tranne quelli di git e `gh`.

<a id="s2"></a>
### S2 · Token nei file al posto di un motore di template · 2026-12-11 · valida
- **Ipotesi:** i file dei kind devono restare leggibili e quasi eseguibili così come sono; un motore di template aggiungerebbe una dipendenza e una sintassi.
- **Tesi:** i valori variabili sono token in maiuscolo (`__NAME__`, `__PACKAGE__`, `__DATE__`, `__AUTHOR__`, `__KIND__`, `__SKELETON_VERSION__`), sostituiti con `str.replace` nei percorsi e nei file di testo.
- **Dimostrazione:** `render` e `copy_tree` in `generate.py`; [VALIDAZIONE V2](3_VALIDAZIONE.md#v2).
- **Conseguenze:** un token in un file con un'estensione non elencata in `TEXT_SUFFIXES` non viene sostituito ([§4](#4-punti-fragili)).

<a id="s3"></a>
### S3 · Il modello in `template/DOC/`, la DOC del kind sopra il modello, la DOC di Skeleton a parte · 2026-12-14 · valida
- **Ipotesi:** servono due cose diverse: un modello generale per ogni progetto, e la documentazione di Skeleton come progetto a sé. Prima `DOC/` faceva da modello, e Skeleton non poteva documentarsi senza cambiare la DOC di ogni progetto futuro.
- **Tesi:** il modello sta in `template/DOC/`; ogni kind ha `kinds/<kind>/DOC/`; il generatore copia la DOC del kind e aggiunge dal modello i file che mancano (gli allegati). `DOC/` documenta Skeleton. Una copia del modello sta in `~/Projects/DOC` per i progetti non generati.
- **Dimostrazione:** `generate.py`, step `DOC`; [VALIDAZIONE V2, V7](3_VALIDAZIONE.md#v2).
- **Conseguenze:** cambiare la struttura del modello vuol dire aggiornare anche le tre DOC dei kind, questa `DOC/` e `~/Projects/DOC` ([§4](#4-punti-fragili)).

<a id="s4"></a>
### S4 · Ogni progetto sa da dove viene · 2026-12-11 · valida
- **Ipotesi:** Skeleton evolve; un progetto nato mesi fa va confrontato con il blueprint di allora.
- **Tesi:** `.skeleton.json` registra kind, versione e commit di Skeleton, data e i file di `DOC/` venuti dal kind.
- **Dimostrazione:** [VALIDAZIONE V2](3_VALIDAZIONE.md#v2).
- **Conseguenze:** la versione va aumentata a ogni cambiamento dei blueprint. Il commit è noto solo se Skeleton è un repository git: installato dal wheel vale `unknown`; con modifiche non committate non le descrive.

<a id="s8"></a>
### S8 · Ogni kind è il progetto che genera · 2026-12-14 · valida
- **Ipotesi:** con il codice in `kinds/<kind>/files/` e la documentazione accanto, un kind non si leggeva come un progetto: per capire cosa si ottiene bisognava generarlo. Due pagine html alla radice di Skeleton con tutto dentro erano grandi e dispersive.
- **Tesi:** `kinds/<kind>/` è già il progetto, con i token al posto dei nomi: codice, `DOC/`, `README.md`, `README.html` ed `example.html`. Il comando lo copia tutto, tranne ciò che esclude il suo `.gitignore`. Ogni pagina html è un file solo, senza dipendenze, che si apre anche senza server. README ed `example.html` sono documenti atomici: non si rimandano a vicenda, ognuno si legge da solo.
- **Dimostrazione:** `generate.py`, step `kind`; [VALIDAZIONE V1, V10](3_VALIDAZIONE.md#v10).
- **Conseguenze:** il `.gitignore` di un kind decide anche cosa si copia. Le pagine html sono scritte a mano: vanno aggiornate con il loro `.md` ([§4](#4-punti-fragili)). Unica differenza di nome tra kind e progetto: nel kind `pyproject.toml` si chiama `pyproject.template.toml`. PyCharm importa ogni `pyproject.toml` come modulo; con due moduli `__NAME__` il suo server interno dava alla pagina di library l'indirizzo di quella di analysis.

## 4. Punti fragili

| punto | rischio | segnale | cosa fare |
|---|---|---|---|
| estensioni dei file nei kind | un file con un'estensione non in `TEXT_SUFFIXES` o `TEXT_NAMES` (es. `.sh`, `.svg`) si copia senza sostituire i token | `grep -rIl '__[A-Z_]*__'` nel progetto generato trova qualcosa | aggiungere l'estensione in `generate.py` |
| `str.replace` dei token | sostituisce ogni occorrenza, anche dove non voluta | un nome di progetto comparso in un punto sbagliato | non usare i token come esempio nei testi dei kind |
| numeri nelle DOC dei kind | invecchiano se cambiano il codice del toy-example o le dipendenze | il toy-example dà risultati diversi da quelli della sua VALIDAZIONE | rifare V3–V5 e aggiornare le DOC dei kind a ogni rilascio |
| struttura delle DOC | se cambia il modello, le DOC dei kind, questa `DOC/` e `~/Projects/DOC` restano indietro | `diff <(grep '^## ' template/DOC/1_MANUALE.md) <(grep '^## ' kinds/library/DOC/1_MANUALE.md)` non è vuoto | aggiornarle insieme al modello |
| dipendenze dei kind | solo `>=`, nessun `uv.lock` nei kind: una versione nuova di torch, Lightning o pandas può rompere un toy-example | test o avvio rapido falliscono su un progetto appena generato | rigenerare e provare a ogni rilascio; valutare limiti superiori |
| `track.py` duplicato | `library` e `analysis` ne hanno due copie identiche | `diff kinds/library/src/__PACKAGE__/track.py kinds/analysis/src/track.py` non è vuoto | correggere entrambe |
| errore a metà generazione | git senza identità o `gh` che fallisce lasciano la cartella; il rilancio dice `already exists` | `command failed:` | cancellare la cartella; pulizia automatica in [§2](#2-prossimi-passi) |
| `README.html` ed `example.html` | scritte a mano: se cambiano un README o i numeri di un toy-example, le pagine restano indietro | una frase o un numero diverso tra un `README.html` e il suo `README.md`, o tra un `example.html` e la VALIDAZIONE del kind | aggiornarle nello stesso commit; i dati degli `example.html` si rifanno facendo girare i toy-example ([VALIDAZIONE V10](3_VALIDAZIONE.md#v10)) |
| file che un IDE importa come progetto | un `pyproject.toml` (o un `package.json`) in un kind diventa un modulo dell'IDE, con il nome `__NAME__`; il server interno di PyCharm confonde le pagine dei kind | moduli `__NAME__@2`, `__NAME__@3` in PyCharm | nel kind il file si chiama `X.template.<ext>`; il comando lo copia come `X.<ext>` |
| `.gitignore` dei kind | decide cosa si copia, ma solo con nomi semplici o `*`: niente `!`, `**` o percorsi con `/` in mezzo | un file che doveva arrivare nel progetto manca, o arriva un file da escludere | tenere i `.gitignore` dei kind semplici; ogni riga vale per un nome in qualunque cartella |
| `gh=` | dipende dal GitHub CLI, dal login e dalla rete; con `public` pubblica nome ed email di git | `command failed: gh repo create` | creare il repository a mano dalla cartella ([MANUALE §8](1_MANUALE.md#8-problemi-frequenti)) |

## 5. Come si sviluppa

1. **Decisione:** un blocco in §3 prima del codice, se cambia un'ipotesi o una scelta.
2. **Codice:** il comando in `skeleton/`; un blueprint in `kinds/<kind>/`, che è già il progetto con i token; la sua documentazione in `kinds/<kind>/DOC/`, con la stessa struttura del modello; il modello in `template/DOC/`. Un blueprint nuovo è una cartella `kinds/<nuovo>/` con un esempio che funziona, `README.md`, `README.html`, `example.html` e la sua `DOC/`; il suo `pyproject.toml` si chiama `pyproject.template.toml`.
3. **Pipeline:** genera in una cartella temporanea e fai girare il toy-example.
   ```bash
   python3 skeleton kind=<kind> name=prova dest=/tmp
   ```
   Poi i comandi del `DOC/1_MANUALE.md §4` del progetto generato. Il terminale stampa il tempo di ogni step.
4. **Verifica:** le verifiche di [VALIDAZIONE](3_VALIDAZIONE.md): nessun token o segnaposto residuo, toy-example che gira, numeri della DOC del kind ancora veri.
5. **Commit e push:** secondo la strategia git qui sotto.
6. **Rilascio:** versione in `pyproject.toml` e `skeleton/__init__.py`, tag `vX.Y.Z`, una riga in §6, [MANUALE §10](1_MANUALE.md#10-versione); se è cambiato il modello, `cp -rT template/DOC ~/Projects/DOC`.

### Strategia git

- **Un ramo, `main`.** Skeleton lo segue una persona, e il lavoro è lineare.
- **Un commit per punto chiuso.** Un blueprint, una correzione, una sezione di documentazione: ognuno il suo commit.
- **Messaggi di una riga, in italiano:** `[ADD]: …` qualcosa di nuovo, `[MOD]: …` una modifica, `[DEL]: …` qualcosa che si toglie. Presente, terza persona, maiuscola iniziale (es. `[ADD]: Tipo website con un sito che spiega frontend e backend`). Nessun corpo.
- **Push quando un punto è concluso**, non a metà.
- **Mai su git:** `.venv/`, `dist/`, cache, segreti, progetti generati per prova. Stanno nel `.gitignore` o fuori dal repository.
- **Tag per le versioni:** `vX.Y.Z` su ogni versione, con una riga in §6. MINOR quando cambia un blueprint o il modello, perché cambiano i progetti generati; PATCH per una correzione che non li cambia.

## 6. Storia

| versione | data | cosa cambia | decisioni |
|---|---|---|---|
| in corso | 2026-12-14 | modello spostato in `template/DOC/`; ogni kind con la DOC completa del suo toy-example al posto degli snippet; token `__AUTHOR__`; `DOC/` documenta Skeleton; autore in `pyproject.toml`; copia del modello in `~/Projects/DOC`; ogni kind è il progetto che genera, con `README.md`, `README.html` ed `example.html`; `README.html` di Skeleton con il compositore del comando; senza `dest=` il progetto nasce accanto a Skeleton; regole della documentazione in `DOC/RATIONALE.md`, per macro argomenti; `pyproject.template.toml` nei kind | P3, S3, S8 |
| v0.2.0 | 2026-12-11 | comando `skeleton`, tre blueprint con toy-example, DOC con le sezioni d'uso compilate dagli snippet, `.skeleton.json` | P1, P2, S1, S2, S4 |
| v0.1.0 | 2025-05-08 | primo scheletro da copiare a mano: `main.py` in `src/`, uv, un notebook | — |

**Decisioni superate**

| # | decisione | superata da | data |
|---|---|---|---|
| S0 | lo scheletro è una cartella da copiare a mano | [S1](#s1) | 2026-12-11 |
| — | `DOC/` di Skeleton è il modello copiato in ogni progetto | [S3](#s3) | 2026-12-14 |
| — | il kind compila solo le sezioni del modello segnate con `<!-- skeleton:nome -->`, con gli snippet | [P3](#p3), [S3](#s3) | 2026-12-14 |
| — | il codice del kind in `kinds/<kind>/files/`, separato da DOC e snippet | [S8](#s8) | 2026-12-14 |
