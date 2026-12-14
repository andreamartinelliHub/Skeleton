# __NAME__

Sito web. Il toy-example: un sito che spiega come funzionano i siti, con un frontend (HTML, CSS, JavaScript) e un backend (Python) che si parlano davvero. Nessuna dipendenza: solo Python e un browser.

Questo README è anche in [README.html](README.html).

## Avvio rapido

```bash
python3 backend/server.py
```

Apri http://localhost:8000. Ogni richiesta finisce nel terminale e in `logs/requests.jsonl`, con tempo e byte.

## Cosa si può fare

| cosa | come |
|---|---|
| cambiare porta | `python3 backend/server.py 8080` |
| provare il backend da terminale | `curl http://localhost:8000/api/time` |
| una nuova risposta del backend | una funzione in `backend/api.py` e una riga in `ROUTES` |
| pubblicare solo il frontend | la cartella `frontend/` su un hosting statico |

## Come è fatto

```
__NAME__/
├── frontend/          ciò che arriva al browser, così com'è
│   ├── index.html     la struttura: cosa c'è nella pagina
│   ├── style.css      l'aspetto: come appare
│   └── app.js         il comportamento: cosa fa, e le chiamate al backend
├── backend/           ciò che resta sul server
│   ├── server.py      serve i file del frontend e smista le richieste /api/
│   └── api.py         le risposte calcolate: ora, eco, contatore, attesa
└── DOC/               la documentazione
```

## Documentazione

Tutto in [`DOC/`](DOC/README.md): chi usa parte dal [MANUALE](DOC/1_MANUALE.md), chi sviluppa dalla [DEV_ROADMAP](DOC/0_DEV_ROADMAP.md).
