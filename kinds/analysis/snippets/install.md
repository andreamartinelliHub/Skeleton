1. Installa [uv](https://docs.astral.sh/uv/), se manca.
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Risultato atteso: `uv --version` risponde.
2. Crea l'ambiente e installa le dipendenze.
   ```bash
   uv sync
   ```
   Risultato atteso: la cartella `.venv/` esiste.
