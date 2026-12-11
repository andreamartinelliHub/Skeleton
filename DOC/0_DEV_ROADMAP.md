# Roadmap per chi sviluppa

> **Per chi:** chi mantiene o sviluppa · **Risponde a:** da dove viene, dove è, dove va, perché è fatto così? · **Non contiene:** istruzioni d'uso (→ [MANUALE](1_MANUALE.md)), esiti delle verifiche (→ [VALIDAZIONE](3_VALIDAZIONE.md))

> Guida: le righe `> Guida` e le parti tra `< >` si tolgono nel documento finale.

## 1. Stato

> Guida: una tabella, una riga per componente.

Versione **<v1.0>** del **<AAAA-MM-GG>**.

| componente | stato | nota |
|---|---|---|
| <…> | fatto / parziale / da fare | <una riga> |

## 2. Prossimi passi

> Guida: in ordine di priorità.

| priorità | cosa | perché | dipende da | decisione |
|---|---|---|---|---|
| 1 | <…> | <…> | <…> | [<P1>](#p1) |

## 3. Decisioni di fondo

> Guida: blocco completo solo per le decisioni **attive e portanti**. Le altre attive stanno nell'indice, una riga ciascuna; le superate stanno in §6. Il registro completo resta nel repository del progetto.

P = problema (dati, dominio) · S = soluzione (codice, struttura, strumenti).

| # | decisione | stato |
|---|---|---|
| [P1](#p1) | <titolo> | valida / da confermare |

<a id="p1"></a>
### P1 · <titolo> · <AAAA-MM-GG> · <valida / da confermare>
- **Ipotesi:** <fatti e vincoli dati per buoni>
- **Tesi:** <la scelta>
- **Dimostrazione:** <notebook, figura, numero>
- **Conseguenze:** <cosa cambia a valle>

## 4. Punti fragili

> Guida: dove il codice si rompe facilmente o dipende da qualcosa di esterno.

| punto | rischio | segnale | cosa fare |
|---|---|---|---|
| <…> | <…> | <es. il log di tempo e spazio di uno step raddoppia> | <…> |

## 5. Come si sviluppa

> Guida: il ciclo di lavoro, in passi numerati.

1. **Decisione:** <un blocco in §3 o nel registro, prima del codice>.
2. **Codice:** <dove si scrive, come si nominano i file>.
3. **Pipeline:** <come si rilancia; dove sta il log di tempo e spazio>.
4. **Verifica:** <cosa controllare prima di committare>.
5. **Commit e push:** secondo la strategia git qui sotto.
6. **Rilascio:** <come nasce una nuova versione; cosa si aggiorna (§1, §6, MANUALE §10)>.

### Strategia git

<!-- skeleton:git -->
- **Un ramo, `main`.** Il lavoro è lineare e lo segue una persona: niente rami lunghi da riallineare.
- **Un commit per punto chiuso.** Non si accumulano giorni di modifiche non salvate.
- **Messaggi di una riga, in italiano:** `[ADD]: …` qualcosa di nuovo, `[MOD]: …` una modifica, `[DEL]: …` qualcosa che si toglie. Presente, terza persona, maiuscola iniziale (es. `[MOD]: Riscrive la sezione 2 del report`). Nessun corpo, nessun trailer.
- **Push quando un punto è concluso**, non a metà.
- **Mai su git:** dati grezzi, cache, segreti (`.env`), output che si rigenerano. Stanno nel `.gitignore`.
- **Tag per le consegne:** `vX.Y` su ogni versione consegnata, con una riga in §6.
<!-- /skeleton:git -->

## 6. Storia

> Guida: una riga per versione, dalla più recente.

| versione | data | cosa cambia | decisioni |
|---|---|---|---|
| <v1.0> | <AAAA-MM-GG> | <…> | <P1, S1> |

**Decisioni superate**

| # | decisione | superata da | data |
|---|---|---|---|
| <P0> | <…> | <P1> | <…> |
