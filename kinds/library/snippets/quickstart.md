```bash
uv run python -m __PACKAGE__
```
Allena la rete sul mix di serie per 10 epoche. In fondo stampa l'errore sulla validazione e quello della persistenza ("domani come oggi"): la rete serve solo se fa meglio. Tempo e spazio di ogni step sono in `runs/steps.jsonl`.
