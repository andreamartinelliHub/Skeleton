# Progetto

> **Per chi:** chi valuta · **Risponde a:** quale problema risolve, con quali requisiti, come è costruita la soluzione? · **Non contiene:** il registro delle decisioni (→ [DEV_ROADMAP](0_DEV_ROADMAP.md)), i termini (→ [GLOSSARIO](GLOSSARIO.md)), gli esiti (→ [VALIDAZIONE](3_VALIDAZIONE.md))

## 1. Il caso d'uso

- **Problema:** <una frase>
- **Chi lo usa:** <…>
- **Scenario:** <una giornata tipo d'uso>
- **Domande a cui risponde:** <elenco>

## 2. Requisiti

> Guida: ogni requisito ha un criterio misurabile e la verifica che lo prova.

| # | requisito | criterio di accettazione | verifica |
|---|---|---|---|
| R1 | <…> | <soglia misurabile> | [V1](3_VALIDAZIONE.md#v1) |

## 3. Il sistema

> Guida: la pipeline, step per step. Tempo e spazio vengono dal log dell'ultima esecuzione completa; i sotto-step stanno nel log.

<!-- skeleton:system -->
```
<input> → <step 1> → <step 2> → <step 3> → <output>
```

| step | input | output | tempo | spazio |
|---|---|---|---|---|
| <1. …> | <…> | <…> | <…> | <…> |
<!-- /skeleton:system -->

## 4. Struttura della consegna

> Guida: due livelli di cartelle. Il dettaglio di ogni cartella sta nel suo README.

<!-- skeleton:structure -->
| file o cartella | ruolo |
|---|---|
| <…> | <…> |
<!-- /skeleton:structure -->

## 5. Scelte di fondo

> Guida: solo le decisioni **attive e più importanti**, una riga ciascuna, con il rimando al blocco completo nella roadmap.

- [<P1>](0_DEV_ROADMAP.md#p1): <la tesi in una riga>
