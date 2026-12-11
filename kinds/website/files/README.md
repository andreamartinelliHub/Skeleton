# __NAME__

Sito web. Esempio di partenza: un sito che spiega come funzionano i siti, con un frontend (HTML, CSS, JavaScript) e un backend (Python) che si parlano davvero.

## Avvio rapido

```bash
python3 backend/server.py
```

Apri http://localhost:8000. Nessuna dipendenza: solo Python e un browser.

## Come è fatto

```
__NAME__/
├── frontend/          ciò che arriva al browser, così com'è
│   ├── index.html     la struttura: cosa c'è nella pagina
│   ├── style.css      l'aspetto: come appare
│   └── app.js         il comportamento: cosa fa, e le chiamate al backend
└── backend/           ciò che resta sul server
    ├── server.py      serve i file del frontend e smista le richieste /api/
    └── api.py         le risposte calcolate: ora, eco, contatore, attesa
```

Ogni richiesta finisce nel terminale e in `logs/requests.jsonl`, con tempo e byte.

## Documentazione

Tutto in [`DOC/`](DOC/README.md): chi usa parte da [MANUALE](DOC/1_MANUALE.md), chi sviluppa da [DEV_ROADMAP](DOC/0_DEV_ROADMAP.md).
