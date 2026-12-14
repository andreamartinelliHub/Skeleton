# Validazione

> **Per chi:** chi valuta · **Risponde a:** cosa è stato verificato, con che risultato, con quali limiti? · **Non contiene:** i prossimi passi (→ [DEV_ROADMAP §2](0_DEV_ROADMAP.md#2-prossimi-passi)), come si usa (→ [MANUALE](1_MANUALE.md))

I risultati vengono dalla prova di riferimento di Skeleton: progetto appena generato, Linux, CPU a 16 core, Python 3.12. I tempi dipendono dalla macchina: rieseguili e aggiorna questa pagina.

## 1. Verifiche

| # | obiettivo | requisito | metodo | esito |
|---|---|---|---|---|
| <a id="v1"></a>V1 | la pipeline gira dopo l'installazione | R1 | `uv sync`, poi `uv run python pipeline.py` | superata |
| <a id="v2"></a>V2 | il report è completo e si consegna da solo | R2, R3 | apertura di `out/01_file_formats.html`; confronto dei numeri con `facts.json` | superata |
| <a id="v3"></a>V3 | la cache evita di rifare le misure | R4 | seconda esecuzione della pipeline | superata |
| <a id="v4"></a>V4 | log di tempo e spazio | R5 | lettura di `out/steps.jsonl` | superata |
| <a id="v5"></a>V5 | le risposte alle quattro domande | R6 | lettura del report | superata |

## 2. Risultati

### V1 · La pipeline gira dopo l'installazione
- **Risultato:** `uv sync` in 1,5 s con la cache di uv già piena; pipeline completa in 51 s, `✓ 01_file_formats`.
- **Si rigenera con:** `uv sync && uv run python pipeline.py`

### V2 · Il report è completo e si consegna da solo
- **Risultato:** un file da 100 kB con le tre figure dentro; tutti i 10 numeri del testo vengono da `facts.json`.
- **Figura:** `out/01_file_formats.html`
- **Si rigenera con:** `uv run python pipeline.py`

### V3 · La cache evita di rifare le misure
- **Risultato:** seconda esecuzione in 5,8 s invece di 51 s; lo step `measures` passa da 44,6 s a 0,02 s, con `cached: true`.
- **Si rigenera con:** `uv run python pipeline.py`, due volte.

### V4 · Log di tempo e spazio
- **Risultato:** due righe per esecuzione (`measures`, `01_file_formats`), entrambe con `status: ok`.
- **Si rigenera con:** qualunque esecuzione; il log si allunga, non si riscrive.

### V5 · Le risposte alle quattro domande

Tabella di 50.000 righe: id, data, categoria, due numeri, una nota.

| formato | MB su disco | zip risparmia | scrittura su disco | lettura da disco |
|---|---|---|---|---|
| parquet | 0,71 | 33 % | 8,5 ms | 2,9 ms |
| feather | 1,43 | 54 % | 2,9 ms | 1,4 ms |
| xlsx | 1,76 | 2 % | 3.075 ms | 2.155 ms |
| csv | 2,29 | 74 % | 61 ms | 5,7 ms |
| sqlite | 2,63 | 64 % | 136 ms | 83 ms |
| pickle | 2,85 | 75 % | 1,5 ms | 0,4 ms |
| json | 5,39 | 87 % | 35 ms | 100 ms |

- **Quanto pesa:** il più leggero è parquet, il più pesante JSON, 7,6 volte tanto.
- **Lo zip:** rende di più su JSON (87 % in meno), quasi nulla su XLSX (2 %), che è già uno zip.
- **RAM o disco:** per il CSV scrivere su disco costa quanto scrivere in RAM (rapporto 1,0): la cache del sistema operativo nasconde il disco. Conta il formato: XLSX è 2.000 volte più lento di pickle.
- **Figura:** `out/fig/01_sizes.png`, `01_zip.png`, `01_speed.png`.

## 3. Prestazioni

- **Pipeline completa:** 51 s la prima volta, 5,8 s con la cache; 0,56 GB di memoria di picco, notebook compreso.
- **Step più pesante:** `measures`, 44,6 s: scrive e legge 7 formati, 3 volte ciascuno; XLSX da solo ne prende più della metà.
- **Spazio:** `.venv/` 0,6 GB; `out/` 184 kB; `data/` 8 kB.

## 4. Rischi e limiti

| rischio o limite | impatto | come si mitiga |
|---|---|---|
| una sola tabella sintetica: con altri tipi di colonne (molto testo, molti null) i rapporti cambiano | medio | ripetere con una tabella vera del cliente, cambiando `table()` |
| tempi su un solo computer, con la cache del sistema operativo attiva | medio | i valori assoluti cambiano; l'ordine tra i formati è più stabile |
| la cache non sa se `formats.py` è cambiato | basso | cancellare `data/` dopo ogni modifica alle misure |

## 5. Conclusioni

- La pipeline va dai dati al report senza passaggi a mano, e ogni numero del report è tracciabile.
- Per lavorare: parquet. Per scambiare: CSV; XLSX solo come uscita per chi usa Excel; JSON per le API; pickle e feather solo come cache privata.
- Per un cliente vero serve la sua tabella al posto di quella sintetica ([DEV_ROADMAP §2](0_DEV_ROADMAP.md#2-prossimi-passi)).
