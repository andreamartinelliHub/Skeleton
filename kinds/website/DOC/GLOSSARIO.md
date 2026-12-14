# Glossario

> **Per chi:** tutti · **Risponde a:** cosa significano i termini?

## Il web

| termine | definizione |
|---|---|
| richiesta | ciò che il browser manda al server: metodo, indirizzo, intestazioni, a volte un corpo |
| risposta | ciò che il server rimanda: codice, intestazioni, corpo |
| metodo | `GET` chiede qualcosa, `POST` manda dati o cambia qualcosa sul server |
| codice di stato | il numero della risposta: 200 tutto bene, 404 non esiste, 500 errore del server |
| intestazione (header) | un'informazione sulla richiesta o sulla risposta, es. `Content-Type` |
| JSON | il formato di testo con cui browser e server si scambiano dati |
| porta | il numero con cui un programma si fa trovare su una macchina, es. 8000 |
| `localhost`, `127.0.0.1` | questa macchina: un indirizzo raggiungibile solo da qui |

## Frontend e backend

| termine | definizione |
|---|---|
| frontend | ciò che arriva al browser e gira lì: HTML, CSS, JavaScript |
| backend | ciò che resta sul server: calcola le risposte e tiene lo stato |
| HTML | la struttura: cosa c'è nella pagina |
| CSS | l'aspetto: come appare |
| JavaScript | il comportamento: cosa succede quando si clicca, e le chiamate al server |
| DOM | la pagina come la vede JavaScript: un albero di elementi che si possono cambiare |
| `fetch` | la funzione di JavaScript che manda una richiesta senza ricaricare la pagina |
| statico | un file mandato così com'è, uguale per tutti |
| dinamico | una risposta calcolata a ogni richiesta |
| stato | ciò che il server ricorda tra una richiesta e l'altra, es. il contatore delle visite |
| API | l'insieme degli indirizzi `/api/...` a cui il backend risponde con dati |
| hosting statico | un servizio che pubblica solo file, senza backend, es. GitHub Pages |

## Misure

| termine | definizione |
|---|---|
| `ms` | il tempo che il server ha impiegato a rispondere, in millisecondi |
| `bytes` | la dimensione del corpo della risposta |
| `logs/requests.jsonl` | il log: una riga JSON per richiesta |
