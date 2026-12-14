# Roadmap per chi sviluppa

> **Per chi:** chi mantiene o sviluppa · **Risponde a:** da dove viene, dove è, dove va, perché è fatto così? · **Non contiene:** istruzioni d'uso (→ [MANUALE](1_MANUALE.md)), esiti delle verifiche (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Stato

Versione **v0.1.0** del **__DATE__**, generata da Skeleton __SKELETON_VERSION__.

| componente | stato | nota |
|---|---|---|
| pagina | fatto | 5 sezioni: richiesta, frontend, backend, ragionamento, struttura |
| frontend | fatto | HTML, CSS con il tema in `:root`, JavaScript con `fetch` |
| server | fatto | statico e `/api/` in un solo processo, solo locale |
| API | fatto | 5 indirizzi più il 404 |
| log delle richieste | fatto | `logs/requests.jsonl`, una riga per richiesta |
| test automatici | da fare | oggi si prova con il browser o con `curl` |
| pubblicazione | da fare | il server è solo per lo sviluppo in locale |

## 2. Prossimi passi

| priorità | cosa | perché | dipende da | decisione |
|---|---|---|---|---|
| 1 | sostituire le sezioni con i contenuti del sito vero | l'esempio serve a partire, non è il prodotto | — | [P1](#p1) |
| 2 | rispondere 400 a un corpo JSON non valido | oggi la richiesta cade senza risposta | — | [S2](#s2) |
| 3 | test delle API con `urllib`, senza browser | ogni modifica ad `api.py` va provata a mano | — | [S1](#s1) |
| 4 | decidere dove pubblicare: hosting statico o server di produzione | `http.server` non va esposto in rete | 1 | [S1](#s1) |

## 3. Decisioni di fondo

P = problema (dati, dominio) · S = soluzione (codice, struttura, strumenti).

| # | decisione | stato |
|---|---|---|
| [P1](#p1) | il sito spiega i siti mentre funziona | valida |
| [S1](#s1) | solo la libreria standard di Python, nessun framework | valida |
| [S2](#s2) | un solo server: `/api/` calcolato, il resto statico | valida |
| S3 | ogni risposta è una funzione `(query, body) → (codice, dati)` registrata in `ROUTES` | valida |
| S4 | ogni richiesta è misurata e scritta in `logs/requests.jsonl` | valida |

<a id="p1"></a>
### P1 · Il sito spiega i siti mentre funziona · __DATE__ · valida
- **Ipotesi:** la differenza tra statico e dinamico, e tra browser e server, si capisce meglio vedendola succedere che leggendola.
- **Tesi:** la pagina spiega il funzionamento e i suoi pulsanti mandano richieste vere; pagina e terminale mostrano andata, ritorno e tempi.
- **Dimostrazione:** [VALIDAZIONE V3](3_VALIDAZIONE.md#v3).
- **Conseguenze:** l'esempio è già un sito vero: i contenuti si sostituiscono, la struttura resta.

<a id="s1"></a>
### S1 · Solo la libreria standard di Python, nessun framework · __DATE__ · valida
- **Ipotesi:** un framework nasconde proprio ciò che l'esempio vuole mostrare (smistamento, intestazioni, stato) e richiede un'installazione.
- **Tesi:** `http.server` e `json` della libreria standard; nel frontend niente librerie, solo HTML, CSS e JavaScript.
- **Dimostrazione:** [VALIDAZIONE V1](3_VALIDAZIONE.md#v1): si avvia con il solo Python.
- **Conseguenze:** il server non è adatto alla produzione. Quando il sito cresce, il passaggio a un framework (es. FastAPI) cambia `server.py`, non il frontend.

<a id="s2"></a>
### S2 · Un solo server: `/api/` calcolato, il resto statico · __DATE__ · valida
- **Ipotesi:** frontend e backend su due porte portano problemi di CORS e due processi da avviare.
- **Tesi:** `server.py` serve i file di `frontend/` e passa ad `api.py` tutto ciò che comincia con `/api/`.
- **Dimostrazione:** `X-Handled-By: backend/api.py` nelle risposte calcolate; [VALIDAZIONE V2, V3](3_VALIDAZIONE.md#v2).
- **Conseguenze:** un comando avvia tutto. Il frontend, da solo, si può pubblicare su un hosting statico.

## 4. Punti fragili

| punto | rischio | segnale | cosa fare |
|---|---|---|---|
| corpo JSON non valido | `json.loads` fallisce e la richiesta cade senza risposta | traceback nel terminale | validare in `_dispatch` e rispondere 400 |
| stato in memoria | il contatore si azzera al riavvio; con più richieste insieme l'incremento non è protetto | numeri che tornano a 0 | un lock, o un file o database per lo stato |
| `HEAD` e metodi non previsti su `/api/` | passano al gestore dei file e rispondono 404 o 501 | 404 inattesi da strumenti che usano `HEAD` | aggiungere i metodi in `server.py` se servono |
| porta fissa 8000 | due progetti insieme si scontrano | `Address already in use` | passare la porta come argomento |

## 5. Come si sviluppa

1. **Decisione:** un blocco in §3 prima del codice, se cambia un'ipotesi o una scelta.
2. **Codice:** contenuti in `frontend/index.html`, aspetto in `frontend/style.css` (il tema in `:root`), comportamento in `frontend/app.js`; una risposta nuova è una funzione in `backend/api.py` più una riga in `ROUTES`.
3. **Pipeline:** `python3 backend/server.py`; il log è `logs/requests.jsonl`.
4. **Verifica:** ogni pulsante della sezione 3 risponde; nessun errore nella console del browser; nessun traceback nel terminale.
5. **Commit e push:** secondo la strategia git qui sotto.
6. **Rilascio:** il tag, una riga in §6, [MANUALE §10](1_MANUALE.md#10-versione).

### Strategia git

- **Un ramo, `main`.** Il lavoro è lineare e lo segue una persona: niente rami lunghi da riallineare.
- **Un commit per punto chiuso.** Non si accumulano giorni di modifiche non salvate.
- **Messaggi di una riga, in italiano:** `[ADD]: …` qualcosa di nuovo, `[MOD]: …` una modifica, `[DEL]: …` qualcosa che si toglie. Presente, terza persona, maiuscola iniziale (es. `[MOD]: Riscrive la sezione 2 della pagina`). Nessun corpo, nessun trailer.
- **Push quando un punto è concluso**, non a metà.
- **Mai su git:** `logs/`, segreti (`.env`). Stanno nel `.gitignore`.
- **Tag per le consegne:** `vX.Y` su ogni versione consegnata, con una riga in §6.

## 6. Storia

| versione | data | cosa cambia | decisioni |
|---|---|---|---|
| v0.1.0 | __DATE__ | esempio di partenza generato da Skeleton __SKELETON_VERSION__ | P1, S1, S2 |

**Decisioni superate**

Nessuna, per ora.
