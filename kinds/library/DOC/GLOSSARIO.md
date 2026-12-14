# Glossario

> **Per chi:** tutti · **Risponde a:** cosa significano i termini?

## Serie e previsione

| termine | definizione |
|---|---|
| serie | sequenza di valori numerici in ordine di tempo |
| finestra (`window`) | i punti passati che la rete vede per fare una previsione |
| orizzonte (`horizon`) | quanti punti futuri la rete prevede |
| persistenza | il previsore più semplice: il prossimo valore è uguale all'ultimo ("domani come oggi") |
| MSE | errore quadratico medio: la media dei quadrati degli errori; più basso è meglio |
| validazione | la parte finale della serie, che la rete non vede in training e su cui si misura l'errore |
| rumore (`noise`) | la variazione casuale aggiunta alle serie sintetiche |

## Rete e training

| termine | definizione |
|---|---|
| rete a 3 livelli (`mlp`) | tre trasformazioni lineari con ReLU in mezzo: finestra → nascosto → nascosto → orizzonte |
| epoca | un passaggio completo sui dati di training |
| iperparametro | un valore scelto prima del training, es. `hidden`, `lr`, `dropout` |
| learning rate (`lr`) | quanto cambiano i pesi a ogni passo |
| dropout | la frazione di neuroni spenti a caso in training, contro l'apprendimento a memoria |
| prova (trial) | un training breve con una combinazione di iperparametri proposta da Optuna |

## Strumenti

| termine | definizione |
|---|---|
| uv | gestisce Python, l'ambiente `.venv/` e le dipendenze |
| Hydra | legge il config e permette di cambiarlo da riga di comando con `chiave=valore` |
| multirun | in Hydra, `-m` e valori separati da virgola: un'esecuzione per valore |
| OmegaConf | la libreria dei config usata da Hydra |
| Lightning | organizza il ciclo di training: chiama gli hook della rete nell'ordine giusto |
| `LightningModule`, `LightningDataModule` | la rete e i dati nella forma che Lightning si aspetta |
| Optuna | cerca gli iperparametri: propone combinazioni e tiene la migliore |
| TPE | l'algoritmo con cui Optuna sceglie la prossima combinazione da provare |

## Design pattern

| termine | definizione |
|---|---|
| Registry | un elenco di oggetti con un nome, da cui si costruisce per nome |
| Strategy | modi intercambiabili di fare la stessa cosa, es. i generatori di serie |
| Template Method | uno schema fisso che chiama passi personalizzabili, es. gli hook di Lightning |
| Facade | una funzione semplice davanti a un insieme di pezzi, es. `train()` |

## Misure

| termine | definizione |
|---|---|
| step | un blocco di lavoro misurato da `track.step`, con un nome |
| `wall_s`, `cpu_s` | tempo reale e tempo di CPU dello step, in secondi |
| `mem_peak_mb` | memoria di picco sopra quella di partenza, in MB |
| `disk_mb` | spazio scritto su disco dallo step, in MB |
| `parent` | lo step che contiene questo |
