| # | operazione | comando | tempo e spazio attesi |
|---|---|---|---|
| 5.1 | avviare il sito | `python3 backend/server.py` | avvio immediato |
| 5.2 | cambiare porta | `python3 backend/server.py 8080` | — |
| 5.3 | aggiungere una risposta del backend | una funzione in `backend/api.py` e una riga in `ROUTES` | — |
| 5.4 | pubblicare solo il frontend | la cartella `frontend/` su un hosting statico | — |

### 5.1 Avviare il sito
- **Scopo:** vedere il sito in locale.
- **Comando:** `python3 backend/server.py`, poi http://localhost:8000. Si ferma con Ctrl+C.
- **Scrive:** `logs/requests.jsonl`, una riga per richiesta (metodo, percorso, codice, millisecondi, byte).

### 5.2 Cambiare porta
- **Scopo:** usare un'altra porta se la 8000 è occupata.

### 5.3 Aggiungere una risposta del backend
- **Scopo:** un nuovo indirizzo `/api/...`.
- **Come:** una funzione `(query, body) → (codice, dati)` in `api.py` e la coppia `("GET", "/api/nome"): funzione` in `ROUTES`. Dal frontend: `fetch("/api/nome")`.

### 5.4 Pubblicare solo il frontend
- **Scopo:** se il sito non ha bisogno del backend, basta un hosting statico (es. GitHub Pages) con il contenuto di `frontend/`.
