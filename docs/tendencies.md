# Recurring choices across relationships

Stage 18 of [#69](https://github.com/donjonson-hash/kristina-brain-core/issues/69).
[SQLite replay](../examples/tendencies.py) · [18 independent controls](experiments/2026-12-19-tendencies.json)
· [Decision receipts](reflection.md) · [Local priorities](priority-revision.md).

This opt-in reader asks whether one value repeatedly receives support in
different relationships, even at different kinds of cost. It evaluates
autonomy, honesty, care and closeness in the same pass. No target trait,
preferred outcome or list of selected relationships is supplied. The result
is a provisional pattern of observed choices. It makes no attribution of
motive and does not change Big Five traits, goals, priorities, profiles,
future rankings or messages.

## Use

Use memory routing in one isolated scope with a stable observer. Assign
consistent partner and context IDs. The host is responsible for their
real-world meaning, the alternatives, forecasts and actual observations.
For each decision keep the original stage 13 receipt and record execution
and consequences through the normal memory path.

```python
from kristina_brain.tendencies import discover_tendencies

history = tuple(receipts)
portrait = await discover_tendencies(brain, "demo", observer_id="writer", history=history)
if portrait.status == "ok":
    for item in portrait.tendencies:
        print(item.value, item.signal, item.days, item.question, item.responses)
```

Recheck `await portrait.is_current(brain, "demo", history=tuple(receipts))`
with the latest receipts and inputs before use. This is a read, not a lock.
On an actual reply use `portrait.delivery_cues("demo", delivery_id=key, text=text)`
and attach those cues to the matching delivery and memory source. Never
convert the proposed question into the character's statement. The supported
first-person forms for honesty are:

* «Я хочу и дальше выбирать честность.»
* «Я не хочу считать честность своей чертой.»
* «Я отменяю своё решение и дальше выбирать честность.»

The first two are available only for a live candidate. The last is available
after a decision to preserve it, even if fresh evidence has changed.
A response closes the question for that value. This pilot supports one
response and optional withdrawal per value, with no automatic reopening.
A later counterexample changes the current finding without erasing what
the character once said. `responses[].evidence` retains the corresponding
historical window separately from today's `days`.

## Selection and limits

1. Query the shared stage 13 decision marker before matching any receipts.
   Require the observer's complete journal in this scope. The pilot withholds
   results above 64 indexed decisions per scope or eight response entries
   per observer. Reject missing, altered or duplicated receipts, invalid
   sources, duplicate executed scenes within a partner/context pair,
   future results and inconsistent ordering. Unexecuted intentions are
   listed separately. Never pool unrelated scopes or infer that two
   arbitrary IDs denote independent people.
2. Require a forecasted trade-off on a value and a rival. One plan must
   predict +1 and −1 and another the reverse. If a feasible plan protects
   the first value without a loss on the rival, that rival supplies no
   test. The selected plan and the actual outcome must both support the
   value to count as support. Otherwise count counterevidence, without
   assuming intent. A predicted loss counts as cost only if it materializes.
   Ambiguous multiple rival losses get no single cost label. Potentially
   relevant unknowns or missing observations defer the conclusion.
3. Examine the last five comparable UTC days in 90 days. Count one case
   per day. Pending evidence takes precedence over counterevidence,
   then support. Ties use the first decision in journal order. Fewer than
   four days are insufficient. A counterexample on the latest day
   challenges the pattern immediately. Require at least four supporting
   days spanning at least 14 calendar days.
4. Among supporting days require a triple with three different partners
   **and** three different contexts. Within that same triple require at
   least two different observed costs. Marginal totals alone can be
   misleading. A pattern isolated to one relationship, one setting or
   one sacrifice may instead reflect a local priority.
5. Replay statements at the time of delivery. A consistency tag binds the
   scope, observer, delivery, dialogue turn, value, selected evidence and
   previous response. A changed or unverifiable source can withhold the
   portrait. The host must retain and authenticate the complete journal.
   Consistency tags cannot recover deleted history.

Thresholds and the trade-off definitions are exploratory engineering
choices. They have not been validated as psychometric measures.

## Reproduction

Run `python examples/tendencies.py` and `pytest -q tests/test_tendencies.py`
in a development checkout. The scripted replay uses temporary SQLite
histories, 32 unrelated messages, consolidation, a restart on day 36,
a counterexample on day 38 and an expired window on day 130. It also
covers refusal, one partner, predicted losses without observed costs,
and an unresolved outcome. No live model or messaging service is used.
