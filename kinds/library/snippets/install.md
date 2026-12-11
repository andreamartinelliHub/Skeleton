1. Installa [uv](https://docs.astral.sh/uv/), se manca.
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Risultato atteso: `uv --version` risponde.
2. Crea l'ambiente e installa le dipendenze.
   ```bash
   uv sync
   ```
   Risultato atteso: la cartella `.venv/` esiste. La prima volta torch impiega qualche minuto.
3. Controlla che tutto funzioni.
   ```bash
   uv run pytest
   ```
   Risultato atteso: tutti i test `passed`, in pochi secondi.
