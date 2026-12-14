# Manuale

> **Per chi:** chi usa · **Risponde a:** a cosa serve, come si installa, si usa e si mantiene? · **Non contiene:** perché è fatto così (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), come è stato verificato (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. A cosa serve

- **Cosa fa:** avvia in locale un sito di una pagina che spiega come funziona un sito: il viaggio di una richiesta, i ruoli di HTML, CSS e JavaScript, il backend. I pulsanti della sezione 3 mandano richieste vere al server e mostrano andata e ritorno.
- **Per chi:** chi parte da qui per costruire un sito con frontend e backend, e vuole vedere i due pezzi parlarsi prima di scrivere il proprio.
- **Cosa non fa:** non è pronto per la produzione: niente HTTPS, niente utenti, stato solo in memoria. Risponde solo da questo computer.

## 2. Cosa ti serve

| cosa | dettaglio |
|---|---|
| sistema | Python 3.10 o più recente e un browser; nessuna libreria da installare |
| dati | nessuno |
| accessi | nessuno |
| spazio su disco | meno di 100 kB; `logs/` cresce di circa 100 byte per richiesta |
| tempo | avvio immediato |

## 3. Installazione

1. Controlla di avere Python 3.10 o più recente.
   ```bash
   python3 --version
   ```
   Risultato atteso: `Python 3.10` o superiore. Non servono altre dipendenze.

## 4. Avvio rapido

```bash
python3 backend/server.py
```

Il terminale stampa `http://localhost:8000  (Ctrl+C to stop)`. Apri http://localhost:8000: la pagina spiega come funziona un sito, e i pulsanti della sezione 3 parlano con il server. Il terminale stampa ogni richiesta, con tempo e byte.

## 5. Uso passo per passo

| # | operazione | comando | tempo e spazio attesi |
|---|---|---|---|
| 5.1 | avviare il sito | `python3 backend/server.py` | avvio immediato; meno di 5 ms per richiesta |
| 5.2 | cambiare porta | `python3 backend/server.py 8080` | — |
| 5.3 | provare il backend | i pulsanti della sezione 3, o `curl http://localhost:8000/api/time` | meno di 1 ms, tranne `/api/slow` |
| 5.4 | aggiungere una risposta del backend | una funzione in `backend/api.py` e una riga in `ROUTES` | — |
| 5.5 | pubblicare solo il frontend | la cartella `frontend/` su un hosting statico | — |

### 5.1 Avviare il sito
- **Scopo:** vedere il sito in locale.
- **Comando:** `python3 backend/server.py`, poi http://localhost:8000. Si ferma con Ctrl+C.
- **Legge:** i file in `frontend/`.
- **Scrive:** `logs/requests.jsonl`, una riga per richiesta (ora, metodo, percorso, codice, millisecondi, byte).

### 5.2 Cambiare porta
- **Scopo:** usare un'altra porta se la 8000 è occupata.

### 5.3 Provare il backend

| indirizzo | cosa mostra |
|---|---|
| `GET /api/time` | qualcosa che sa solo il server: la sua ora e il fuso orario |
| `POST /api/echo` | il browser manda un testo, il server lo legge e risponde |
| `GET /api/visits`, `POST /api/visits` | un contatore che vive sul server: tutti i browser vedono lo stesso numero |
| `GET /api/slow?ms=800` | una risposta che si fa aspettare, come una query pesante; al massimo 5 s |
| `GET /api/nothing` | un indirizzo che non esiste: codice 404 |

### 5.4 Aggiungere una risposta del backend
- **Scopo:** un nuovo indirizzo `/api/...`.
- **Come:** una funzione `(query, body) → (codice, dati)` in `api.py` e la coppia `("GET", "/api/nome"): funzione` in `ROUTES`. Dal frontend: `fetch("/api/nome")`. Si riavvia il server.

### 5.5 Pubblicare solo il frontend
- **Scopo:** se il sito non ha bisogno del backend, basta un hosting statico (es. GitHub Pages) con il contenuto di `frontend/`. I pulsanti della sezione 3 non avranno risposta.

## 6. Leggere i risultati

| output | cosa contiene | come si legge |
|---|---|---|
| la pagina, sezione 3 | la richiesta mandata e la risposta: codice, tempo, `Content-Type`, `X-Handled-By`, il JSON | `X-Handled-By: backend/api.py` vuol dire che la risposta è stata calcolata, non letta da un file |
| il terminale | una riga per richiesta: ora, metodo, percorso, codice, ms, byte | i file statici costano meno di 5 ms; le API meno di 1 ms, tranne `/api/slow` |
| `logs/requests.jsonl` | le stesse righe, in JSON | per contare richieste o cercare le lente |

## 7. Configurazione

| parametro | dove | default | effetto |
|---|---|---|---|
| porta | primo argomento di `server.py` | `8000` | dove risponde il sito |
| tema | `:root` in `frontend/style.css` | — | colori e misure di tutta la pagina |
| attesa massima di `/api/slow` | `slow` in `backend/api.py` | 5000 ms | protegge il server da attese troppo lunghe |

## 8. Problemi frequenti

| sintomo | causa | soluzione |
|---|---|---|
| `OSError: [Errno 98] Address already in use` | la porta 8000 è occupata, spesso da un server lasciato acceso | Ctrl+C nell'altro terminale, oppure `python3 backend/server.py 8080` |
| la pagina mostra `✗ nessuna risposta: il server è acceso?` | il server è spento, o la pagina è aperta come file | avvia il server e apri http://localhost:8000, non il file |
| il sito non si apre da un altro computer | il server ascolta solo su `127.0.0.1` | è voluto: per la rete serve un server di produzione ([DEV_ROADMAP §2](0_DEV_ROADMAP.md#2-prossimi-passi)) |
| il contatore torna a 0 | lo stato vive nella memoria del server | si azzera a ogni riavvio: per tenerlo serve un file o un database |

## 9. Manutenzione

- **Aggiornare i contenuti:** si modificano i file in `frontend/`; basta ricaricare la pagina.
- **Aggiornare il backend:** si modifica `backend/api.py` e si riavvia il server.
- **Controllare tempo e spazio:** `logs/requests.jsonl`; si può cancellare quando si vuole.
- **Chi contattare:** __AUTHOR__.

## 10. Versione

Versione **v0.1.0** del **__DATE__**: prima versione, l'esempio di partenza generato da Skeleton __SKELETON_VERSION__. La storia completa è nella [DEV_ROADMAP §6](0_DEV_ROADMAP.md#6-storia).
