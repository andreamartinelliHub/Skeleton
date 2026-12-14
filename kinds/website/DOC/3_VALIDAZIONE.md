# Validazione

> **Per chi:** chi valuta · **Risponde a:** cosa è stato verificato, con che risultato, con quali limiti? · **Non contiene:** i prossimi passi (→ [DEV_ROADMAP §2](0_DEV_ROADMAP.md#2-prossimi-passi)), come si usa (→ [MANUALE](1_MANUALE.md))

I risultati vengono dalla prova di riferimento di Skeleton: progetto appena generato, Linux, Python 3.14, richieste fatte con `curl` dalla stessa macchina. Rieseguile e aggiorna questa pagina.

## 1. Verifiche

| # | obiettivo | requisito | metodo | esito |
|---|---|---|---|---|
| <a id="v1"></a>V1 | avvio senza dipendenze | R1 | `python3 backend/server.py 8765` in un progetto appena generato | superata |
| <a id="v2"></a>V2 | file statici | R2 | `curl` di `/`, `/style.css`, `/app.js` | superata |
| <a id="v3"></a>V3 | risposte del backend e stato | R3, R4 | `curl` dei 5 indirizzi e di uno inesistente | superata |
| <a id="v4"></a>V4 | log delle richieste | R5 | lettura di `logs/requests.jsonl` | superata |
| <a id="v5"></a>V5 | solo locale | R6 | lettura di `server.py` | superata |

## 2. Risultati

### V1 · Avvio senza dipendenze
- **Risultato:** il server risponde alla prima richiesta senza installare nulla.
- **Si rigenera con:** `python3 backend/server.py`

### V2 · File statici
- **Risultato:** codice 200 per tutti e tre; `index.html` 5.605 byte, `style.css` 2.591, `app.js` 2.151: la dimensione esatta dei file.
- **Si rigenera con:** `curl -s -o /dev/null -w "%{http_code} %{size_download}\n" http://localhost:8000/`

### V3 · Risposte del backend e stato

| richiesta | risposta |
|---|---|
| `GET /api/time` | `{"server_time": "…T11:11:52+01:00", "timezone": "CET"}` |
| `POST /api/echo` con `{"text": "ciao"}` | `{"you_sent": "ciao", "characters": 4, "uppercase": "CIAO"}` |
| `GET`, poi due `POST /api/visits` | `0`, poi `1`, poi `2` |
| `GET /api/slow?ms=300` | `{"waited_ms": 300}` in 301 ms |
| `GET /api/nope` | codice 404, `{"error": "this address does not exist"}` |

- **Si rigenera con:** i pulsanti della sezione 3, oppure `curl` sugli stessi indirizzi.

### V4 · Log delle richieste
- **Risultato:** 10 richieste, 10 righe, ognuna con ora, metodo, percorso, codice, millisecondi e byte.
- **Si rigenera con:** qualunque richiesta; il log si allunga, non si riscrive.

### V5 · Solo locale
- **Risultato:** `ThreadingHTTPServer(("127.0.0.1", port), …)`: il server non accetta connessioni da altre macchine.

## 3. Prestazioni

- **File statici:** 3,6 ms la prima richiesta, 0,2–0,3 ms le successive.
- **API:** 0,1–0,2 ms; `/api/slow` dura quanto l'attesa chiesta.
- **Step più pesante:** la prima richiesta di `index.html`.
- **Spazio:** circa 100 byte di log per richiesta.

## 4. Rischi e limiti

| rischio o limite | impatto | come si mitiga |
|---|---|---|
| `http.server` non è fatto per la produzione: niente HTTPS, nessuna protezione dal carico | alto, se esposto in rete | per pubblicare serve un server di produzione o un hosting |
| lo stato vive in memoria: si perde al riavvio | medio | un file o un database per ciò che deve restare |
| un corpo JSON non valido fa cadere la richiesta senza una risposta 400 | basso | validare il corpo in `_dispatch` e rispondere 400 |
| provato solo con `curl` e un browser sulla stessa macchina | basso | provare da un altro browser prima di consegnare |

## 5. Conclusioni

- Il sito si avvia senza installare nulla e mostra davvero la differenza tra statico e dinamico.
- È una base per imparare e per prototipi in locale; non va esposto in rete così com'è.
