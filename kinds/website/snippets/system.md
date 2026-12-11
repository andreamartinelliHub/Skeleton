```
browser ──GET /index.html──▶ server.py ──file──▶ frontend/          (statico)
browser ──fetch /api/...───▶ server.py ──chiama─▶ api.py ──JSON──▶  (dinamico)
```

| step | input | output | tempo | spazio |
|---|---|---|---|---|
| richiesta statica | percorso del file | il file, così com'è | <da logs/requests.jsonl> | <byte> |
| richiesta API | metodo, percorso, corpo JSON | risposta JSON calcolata | <da logs/requests.jsonl> | <byte> |

**Ruoli**
- `index.html`: la struttura. `style.css`: l'aspetto, con tutti i valori del tema in `:root`. `app.js`: il comportamento.
- `server.py`: decide se una richiesta è un file o una chiamata API. `api.py`: calcola le risposte e tiene lo stato.
