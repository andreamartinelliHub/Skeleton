# Glossario

> **Per chi:** tutti · **Risponde a:** cosa significano i termini?

## Formati di file

| termine | definizione |
|---|---|
| CSV | testo, una riga per record, valori separati da virgole; lo apre qualunque programma |
| JSON | testo strutturato, nato per lo scambio tra browser e server; ripete i nomi dei campi |
| XLSX | il formato di Excel: un insieme di file XML compressi in uno zip |
| SQLite | un database relazionale in un solo file, senza server |
| pickle | il formato con cui Python salva i suoi oggetti; si legge solo da Python e non va aperto da fonti esterne |
| Parquet | formato binario a colonne e compresso, per l'analisi di grandi dati |
| Feather | formato binario a colonne, per passare tabelle tra programmi alla velocità della memoria |
| a colonne | i valori di una colonna stanno vicini: si comprimono meglio e si leggono solo le colonne che servono |
| zip | un archivio compresso; risparmia molto sul testo, poco su ciò che è già compresso |

## Misure

| termine | definizione |
|---|---|
| in RAM | scrivere o leggere da un buffer in memoria, senza toccare il disco |
| su disco | scrivere o leggere un file; il sistema operativo passa prima da una cache in memoria |
| caso migliore | il più breve di più tentativi: il meno disturbato dal resto del computer |
| step | un blocco di lavoro misurato da `track.step`, con un nome |
| `wall_s`, `cpu_s` | tempo reale e tempo di CPU dello step, in secondi |
| `mem_peak_mb` | memoria di picco sopra quella di partenza, processi figli compresi, in MB |
| `disk_mb` | spazio scritto dallo step nelle cartelle indicate, in MB |

## Pipeline e report

| termine | definizione |
|---|---|
| pipeline | `pipeline.py`: esegue i notebook in ordine e misura ognuno |
| notebook | il flusso dell'analisi: una domanda per sezione, una chiamata per cella |
| fact | un numero salvato in `out/facts.json` per citarlo nel report come `{{nome}}` |
| report | il testo in `reports/0x.md`, trasformato in un HTML con figure e numeri dentro |
| cache | le misure già fatte, in `data/`: si riusano finché non si cancellano |

## Strumenti

| termine | definizione |
|---|---|
| uv | gestisce Python, l'ambiente `.venv/` e le dipendenze |
| Jupyter | l'ambiente dei notebook; `nbconvert` li esegue dalla riga di comando |
| pandas | la libreria delle tabelle in Python |
| matplotlib | la libreria delle figure |
