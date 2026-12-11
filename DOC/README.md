# <Nome del progetto> · consegna <versione>

> Scheletro della consegna. Le righe `> Guida` e le parti tra `< >` si tolgono nel documento finale.

<Una frase: cosa è e a cosa serve.>

| | |
|---|---|
| versione | <v1.0> |
| data | <AAAA-MM-GG> |
| deliverable | <nome del deliverable> |
| autori | <nomi> |
| contatto | <chi chiamare> |

## Da dove partire

- **Chi usa** → [1_MANUALE.md](1_MANUALE.md): basta da solo per usare ciò che è consegnato.
- **Chi mantiene o sviluppa** → [0_DEV_ROADMAP.md](0_DEV_ROADMAP.md): stato, prossimi passi, decisioni, come si sviluppa.

## I documenti

| file | per chi | risponde a |
|---|---|---|
| [0_DEV_ROADMAP.md](0_DEV_ROADMAP.md) | chi mantiene o sviluppa | da dove viene, dove è, dove va, perché è fatto così? |
| [1_MANUALE.md](1_MANUALE.md) | chi usa | a cosa serve? come lo installo, lo uso, lo mantengo? |
| [2_PROGETTO.md](2_PROGETTO.md) | chi valuta | quale problema risolve? come è fatto? cosa contiene la consegna? |
| [3_VALIDAZIONE.md](3_VALIDAZIONE.md) | chi valuta | cosa è stato verificato? con che risultati? quali limiti? |
| [GLOSSARIO.md](GLOSSARIO.md) | tutti | cosa significano i termini? |
| [allegati/](allegati/README.md) | chi cerca il dettaglio | il dettaglio che appesantirebbe una sezione |

## Il pacchetto

> Guida: solo le cartelle principali. Il dettaglio dei file sta in [PROGETTO §4](2_PROGETTO.md#4-struttura-della-consegna).

| cartella | contenuto |
|---|---|
| `docs/` | questi documenti |
| `<codice>/` | <il codice> |
| `<dati>/` | <i dati, con data dictionary e checksum> |
| `<output>/` | <report, figure, presentazioni> |

## Rationale della documentazione

> Guida: le regole con cui è costruita questa documentazione. Valgono per ogni progetto; nella consegna finale si possono tenere, perché aiutano chi legge a orientarsi.

- **Meno file, una domanda per file.** La struttura classica (Design, Piano di sviluppo, Rilascio, Requisiti, Manuale, Validazioni) era lunga da compilare a mano e si ripeteva. Qui ogni file risponde a una domanda sola, per un pubblico preciso: è più facile scriverlo e più facile trovarci le cose.

- **Due ingressi.** Chi usa parte dal manuale, chi mantiene o sviluppa dalla roadmap. Il manuale è il documento principale: alla consegna l'utente deve avere chiaro soprattutto come si usa ciò che riceve.

- **Ogni informazione in un solo posto.** La panoramica stava in tre documenti, i criteri in due, l'uso e la struttura in due. Ora ogni informazione ha un posto e gli altri documenti rimandano con un link: niente da tenere allineato a mano.

- **Una riga d'identità in testa a ogni documento.** *Per chi · Risponde a · Non contiene.* "Non contiene" dice dove sta ciò che manca: è ciò che impedisce a un documento di allargarsi verso gli altri.

- **La struttura guida, non i limiti di lunghezza.** Le sezioni sono fisse e dicono cosa scrivere. Se un documento diventa molto lungo, è un caso eccezionale che non si può evitare. Gli allegati, facoltativi, servono solo quando una sezione deve restare un quadro d'insieme.

- **Decisioni come ipotesi e tesi.** Ogni decisione ha ipotesi (fatti e vincoli), tesi (la scelta), dimostrazione (dove sta l'evidenza) e conseguenze. Le decisioni sul problema (P) sono separate da quelle sulla soluzione (S): si documenta sia come si è affrontato il problema, sia come si è costruita la risposta. Il blocco completo sta nella roadmap; il progetto riporta solo le decisioni attive e più importanti.

- **Una pipeline con tempo e spazio.** La soluzione è una catena di step con un nome. Ogni step registra tempo, memoria e disco, così si controlla da solo e si vede subito quale è lento o pesante. La tabella degli step sta in [PROGETTO §3](2_PROGETTO.md#3-il-sistema).

- **Glossario sempre separato.** Serve a tutti i pubblici. Un termine si definisce una volta sola, e ogni documento lo usa con lo stesso significato.

- **Markdown e frasi brevi.** I `.md` si leggono anche non renderizzati, si scrivono a mano e si confrontano bene in git. Struttura chiara (titoli, tabelle, liste) e una frase per messaggio.

- **Maiuscolo per i documenti principali, minuscolo per i secondari.** I documenti che ogni progetto ha (`README.md`, `0_DEV_ROADMAP.md`, `1_MANUALE.md`…) sono in maiuscolo: saltano all'occhio. I file propri di ogni progetto (allegati, note, riassunti) e le cartelle sono in minuscolo. Sempre `_` al posto degli spazi.

- **Rimandi brevi, in maiuscolo.** Un rimando a un altro documento mostra il nome del file senza numero né estensione, e il numero di sezione: `[PROGETTO §3](2_PROGETTO.md#3-il-sistema)`. È più corto del nome del file, si riconosce subito e resta in maiuscolo come il file. Per la roadmap il nome è `DEV_ROADMAP`, così l'etichetta `_DEV_` resta visibile.

- **Numeri per l'ordine.** Il numero davanti al nome dà l'ordine dei documenti. `0_` vuol dire "fondamenta", non "da leggere per primo": l'ingresso lo indica questo README.

- **Una strategia git dichiarata.** Ogni progetto dice come si usano rami, commit, push e tag ([DEV_ROADMAP §5](0_DEV_ROADMAP.md#5-come-si-sviluppa)). I messaggi seguono sempre la stessa forma (`[ADD]`, `[MOD]`, `[DEL]`, una riga in italiano): la storia si legge come un elenco di cambiamenti, in ogni progetto allo stesso modo.

- **`_DEV_` per i documenti degli sviluppatori.** In generale i documenti sono per tutti. Quelli essenzialmente per chi mantiene o sviluppa portano `_DEV_` nel nome: chi usa sa subito che può saltarli.

- **Le righe `> Guida` sono impalcatura.** Dicono cosa scrivere in ogni sezione e si tolgono nel documento finale, insieme alle parti tra `< >`.
