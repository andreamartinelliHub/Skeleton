# Manuale

> **Per chi:** chi usa · **Risponde a:** a cosa serve, come si installa, si usa e si mantiene? · **Non contiene:** perché è fatto così (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), come è stato verificato (→ [VALIDAZIONE](3_VALIDAZIONE.md))

> Guida: è il documento principale. Chi lo legge deve poter usare la consegna senza aprire gli altri. Passi numerati, un comando per passo, sempre il risultato atteso.

## 1. A cosa serve

- **Cosa fa:** <…>
- **Per chi:** <…>
- **Cosa non fa:** <…>

## 2. Cosa ti serve

| cosa | dettaglio |
|---|---|
| sistema | <sistema operativo, linguaggi, versioni> |
| dati | <quali file, quanto pesano> |
| accessi | <credenziali, permessi: dove si impostano, mai il loro valore> |
| spazio su disco | <…> |
| tempo | <la prima volta, le successive> |

## 3. Installazione

> Guida: ogni passo = comando + cosa si deve vedere.

<!-- skeleton:install -->
1. <Passo.>
   ```bash
   <comando>
   ```
   Risultato atteso: <…>
<!-- /skeleton:install -->

## 4. Avvio rapido

> Guida: il percorso più corto per vedere un risultato, in pochi minuti.

<!-- skeleton:quickstart -->
```bash
<comando>
```
Apri `<file>`: <cosa si vede>.
<!-- /skeleton:quickstart -->

## 5. Uso passo per passo

> Guida: una sottosezione per operazione, nell'ordine della pipeline ([PROGETTO §3](2_PROGETTO.md#3-il-sistema)). La tabella dà il quadro, le sottosezioni il dettaglio.

<!-- skeleton:usage -->
| # | operazione | comando | tempo e spazio attesi |
|---|---|---|---|
| 5.1 | <…> | `<…>` | <…> |

### 5.1 <Operazione>
- **Scopo:** <…>
- **Comando:** `<…>`
- **Legge:** <input>
- **Scrive:** <output>
- **Tempo e spazio attesi:** <…>
<!-- /skeleton:usage -->

## 6. Leggere i risultati

> Guida: una riga per output.

| output | cosa contiene | come si legge |
|---|---|---|
| <…> | <…> | <…> |

## 7. Configurazione

> Guida: solo i parametri che chi usa può cambiare.

| parametro | dove | default | effetto |
|---|---|---|---|
| <…> | <file> | <…> | <…> |

## 8. Problemi frequenti

> Guida: dal più frequente.

| sintomo | causa | soluzione |
|---|---|---|
| <…> | <…> | <…> |

## 9. Manutenzione

> Guida: solo la manutenzione operativa. Cambiare il codice o le regole sta nella [DEV_ROADMAP §5](0_DEV_ROADMAP.md#5-come-si-sviluppa).

- **Aggiornare i dati:** <…>
- **Controllare tempo e spazio:** <dove sta il log di ogni step>
- **Chi contattare:** <…>

## 10. Versione

Versione **<v1.0>** del **<AAAA-MM-GG>**: <cosa cambia per chi usa, una riga>. La storia completa è nella [DEV_ROADMAP §6](0_DEV_ROADMAP.md#6-storia).
