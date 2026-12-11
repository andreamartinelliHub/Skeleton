```
src/*.py (funzioni) → notebooks/0x_*.ipynb (flusso) → out/fig, out/facts.json → reports/0x.md (testo) → out/0x_*.html
```

| step | input | output | tempo | spazio |
|---|---|---|---|---|
| 01_file_formats | tabella sintetica | misure in `data/`, figure, numeri, report | <dal log> | <dal log> |

**Regole del flusso**
- Il codice sta in `src/`: nel notebook una riga per chiamata.
- Ogni sezione segue la forma domanda → scelta → risultato → figura.
- I numeri del report vengono da `out/facts.json`, mai ricopiati a mano.
- Il report si scrive in `.md` e diventa `.html`: il `.md` si legge su GitHub, l'`.html` si consegna.
