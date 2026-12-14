# Progetto

> **Per chi:** chi valuta · **Risponde a:** quale problema risolve, con quali requisiti, come è costruita la soluzione? · **Non contiene:** il registro delle decisioni (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), i termini (→ [GLOSSARIO](GLOSSARIO.md)), gli esiti (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Il caso d'uso

- **Problema:** chi viene da Python fatica a vedere come si dividono il lavoro browser e server, e cosa passa tra i due.
- **Chi lo usa:** chi costruisce un sito con frontend e backend e vuole una base minima, senza framework, da far crescere.
- **Scenario:** si avvia il server, si apre la pagina, si premono i pulsanti e si guarda nel terminale e nella pagina ogni richiesta con la sua risposta. Poi si sostituiscono le sezioni con i contenuti veri e si aggiungono le risposte che servono.
- **Domande a cui risponde:**
  - cosa succede tra il clic e la pagina?
  - cosa fanno HTML, CSS e JavaScript, ciascuno?
  - cosa è statico e cosa è calcolato dal server?
  - dove vive lo stato, e chi lo vede?

## 2. Requisiti

| # | requisito | criterio di accettazione | verifica |
|---|---|---|---|
| R1 | si avvia senza installare nulla | `python3 backend/server.py` con la sola libreria standard | [V1](3_VALIDAZIONE.md#v1) |
| R2 | serve i file del frontend così come sono | `index.html`, `style.css`, `app.js` con codice 200 e la loro dimensione esatta | [V2](3_VALIDAZIONE.md#v2) |
| R3 | ogni API risponde come previsto | i 5 indirizzi rispondono in JSON; un indirizzo sconosciuto dà 404 | [V3](3_VALIDAZIONE.md#v3) |
| R4 | lo stato è sul server ed è condiviso | il contatore cresce di 1 a ogni `POST /api/visits` | [V3](3_VALIDAZIONE.md#v3) |
| R5 | ogni richiesta è registrata con tempo e byte | una riga per richiesta in `logs/requests.jsonl` | [V4](3_VALIDAZIONE.md#v4) |
| R6 | il server non è raggiungibile da fuori | ascolta solo su `127.0.0.1` | [V5](3_VALIDAZIONE.md#v5) |

## 3. Il sistema

```
browser ──GET /index.html──▶ server.py ──file──▶ frontend/          (statico)
browser ──fetch /api/...───▶ server.py ──chiama─▶ api.py ──JSON──▶  (dinamico)
```

Tempo e spazio dalla prova di riferimento ([VALIDAZIONE §3](3_VALIDAZIONE.md#3-prestazioni)), da `logs/requests.jsonl`.

| step | input | output | tempo | spazio |
|---|---|---|---|---|
| richiesta statica | percorso del file | il file, così com'è | 0,2–3,6 ms | 2,2–5,6 kB |
| richiesta API | metodo, percorso, corpo JSON | risposta JSON calcolata | 0,1–0,2 ms (`/api/slow`: l'attesa chiesta) | 13–63 byte |

**Ruoli**
- `index.html`: la struttura. `style.css`: l'aspetto, con tutti i valori del tema in `:root`. `app.js`: il comportamento.
- `server.py`: decide se una richiesta è un file o una chiamata API. `api.py`: calcola le risposte e tiene lo stato.

## 4. Struttura della consegna

| file o cartella | ruolo |
|---|---|
| `README.md`, `README.html` | ingresso: avvio rapido, cosa si può fare, come è fatto; l'html è lo stesso testo da leggere nel browser |
| `example.html` | il toy-example spiegato, con le risposte vere del server; si riscrive o si toglie con l'esempio |
| `frontend/index.html` | la struttura della pagina |
| `frontend/style.css` | l'aspetto; il tema in cima, come variabili |
| `frontend/app.js` | il comportamento e le chiamate al backend |
| `backend/server.py` | il server: file statici e smistamento di `/api/` |
| `backend/api.py` | le risposte calcolate e lo stato condiviso |
| `logs/` | una riga per richiesta (fuori da git) |
| `DOC/` | la documentazione |

## 5. Scelte di fondo

- [P1](0_DEV_ROADMAP.md#p1): il sito spiega i siti mentre funziona.
- [S1](0_DEV_ROADMAP.md#s1): solo la libreria standard di Python, nessun framework.
- [S2](0_DEV_ROADMAP.md#s2): un solo server, `/api/` calcolato, il resto statico.
