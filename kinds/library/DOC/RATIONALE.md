# Rationale

> **Per chi:** chi scrive o legge la documentazione · **Risponde a:** con quali regole è costruita? · **Non contiene:** il progetto (→ [README](README.md))

Le regole valgono per ogni progetto. Nella consegna finale si tengono: aiutano chi legge a orientarsi.

## 1. Pochi documenti, ognuno con una domanda

- **Una domanda per file.** La struttura classica (Design, Piano di sviluppo, Rilascio, Requisiti, Manuale, Validazioni) era lunga da compilare e si ripeteva. Qui ogni file risponde a una domanda sola, per un pubblico preciso. Ogni informazione ha un posto: gli altri documenti rimandano con un link. Le sezioni sono fisse e dicono cosa scrivere.
- **Due ingressi.** Chi usa parte dal MANUALE, chi mantiene o sviluppa dalla DEV_ROADMAP. Il MANUALE è il documento principale: chi riceve il progetto deve capire soprattutto come si usa.
- **Una riga d'identità in testa a ogni documento.** *Per chi · Risponde a · Non contiene.* "Non contiene" dice dove sta ciò che manca, e impedisce a un documento di allargarsi verso gli altri.
- **Glossario separato.** Un termine si definisce una volta sola e vale per tutti i documenti.

## 2. Il contenuto

- **Decisioni come ipotesi e tesi.** Ogni decisione ha ipotesi (fatti e vincoli), tesi (la scelta), dimostrazione (dove sta l'evidenza) e conseguenze. Le decisioni sul problema (P) sono separate da quelle sulla soluzione (S). Il blocco completo sta nella DEV_ROADMAP; il PROGETTO riporta solo le decisioni attive più importanti.
- **Una pipeline con tempo e spazio.** La soluzione è una catena di step con un nome. Ogni step registra tempo, memoria e disco: si vede subito quale è lento o pesante ([PROGETTO §3](2_PROGETTO.md#3-il-sistema)).
- **Una strategia git dichiarata.** Ogni progetto dice come usa rami, commit, push e tag ([DEV_ROADMAP §5](0_DEV_ROADMAP.md#5-come-si-sviluppa)). I messaggi hanno sempre la stessa forma: `[ADD]`, `[MOD]`, `[DEL]`, una riga in italiano.

## 3. La scrittura

- **Markdown e frasi brevi.** I `.md` si leggono anche senza renderizzarli, si scrivono a mano e si confrontano bene in git. Titoli, tabelle, liste; una frase per messaggio.
- **Le righe `> Guida` sono impalcatura.** Dicono cosa scrivere in ogni sezione. Si tolgono nel documento finale, con le parti tra `< >`.

## 4. Nomi e rimandi

- **Maiuscolo per i documenti di ogni progetto, minuscolo per il resto.** `README.md`, `0_DEV_ROADMAP.md`, `1_MANUALE.md`… saltano all'occhio. Allegati, note e cartelle sono in minuscolo. Sempre `_` al posto degli spazi.
- **Numeri per l'ordine.** Il numero davanti al nome dà l'ordine. `0_` vuol dire "fondamenta", non "da leggere per primo".
- **`_DEV_` per i documenti di chi sviluppa.** Chi usa sa subito che può saltarli.
- **Rimandi brevi.** Un rimando mostra il nome del documento senza numero né estensione, più la sezione: `[PROGETTO §3](2_PROGETTO.md#3-il-sistema)`. Per la roadmap il nome è `DEV_ROADMAP`.
- **Il README non esce da `DOC/`.** È l'ingresso della documentazione: rimanda solo ai documenti di `DOC/`, così si legge da solo anche copiato in un altro progetto.
