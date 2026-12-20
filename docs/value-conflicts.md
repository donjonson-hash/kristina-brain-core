# Comparing plans when values conflict

Stage 12 of [#69](https://github.com/donjonson-hash/kristina-brain-core/issues/69).
[Replay](../examples/value_conflicts.py) · [Independent scenes](experiments/2026-12-19-value-conflicts.json)
· [Evidence rules](convictions.md) · [Earlier single-principle preview](choice.md)

## Scope

This offline pilot separates the character's recorded commitments from the
planner's model of what can happen. It cannot determine a real person's
motive or establish free will. No dialogue, live profile, storage schema,
dispatch, learning or goal selection changes.

The caller supplies a feasible action vocabulary, a resource budget, effect
estimates and explicit compatibility links. The public preview accepts no
weights, preferred action or priority order. It looks up **four** specific
Russian propositions in the existing opted-in conviction history. Each
requires two distinct, receipt-backed affirmative experiences that remain
current. Missing, contested, negated or withdrawn values block the comparison.
A past violation alone does not rescind a value.

| Column | Personal proposition |
| --- | --- |
| autonomy | самостоятельность требует свободы выбора |
| honesty | доверие требует честности |
| care | забота требует помощи |
| closeness | близость требует общения |

These mappings are pilot assumptions. The example teaches a fictional
writer with synthetic events. It does not claim the live character holds
those beliefs. Explicit comparisons like “самостоятельность имеет приоритет
перед близостью” require their own pair of experiences. Calling
`priority_claim(higher, lower)` produces the supported form for inspection.
A missing comparison leaves both orders admissible. A cycle blocks a
recommendation. There is no inference from frequency or one earlier refusal.

## Calling the preview

```python
from kristina_brain.value_conflicts import Part, Situation, preview_value_conflict

situation = Situation((
    Part("fly", (-1, 1, 0, 1)),
    Part("stay", (1, 1, 0, 0)),
    Part("call", (0, 0, 1, 1), attach_to=("stay",)),
), capacity=2)
request = dict(observer_id="writer", scene_id="tickets", situation=situation)
view = await preview_value_conflict(brain, "demo", **request)
if await view.is_current(brain, "demo", **request):
    print(view.result.possible, view.result.recommended)
```

Use opaque, immutable action IDs. Assign a new scene or action ID when its
meaning changes. Bind the same situation and identities on revalidation.
Never reuse a preview after the dialogue or underlying evidence changes.
The view is advisory and does not reserve resources.

* Supply two to eight parts with at least two base actions. Each effect is
  -1 (loss), 0 (neutral), 1 (support) or None (unknown). A planner must
  explicitly estimate all four columns. At most four facts can be unknown.
* The engine builds feasible base plans and pairs of a base with one
  compatible additional act. A helper cannot be taken alone. Units must be
  positive integers. Total units cannot exceed capacity. Effects are combined
  per column. A loss persists, otherwise uncertainty persists, otherwise
  support wins over neutrality. Do not compose actions with unmodelled
  interactions. This is bounded composition, not open-ended invention.
* Enumerate the strict orders consistent with supported priorities, at most
  24. For each completion of unknown facts, compare plans lexicographically
  in each order. A shared part has the same consequence across all plans
  in a completion. Other unknowns vary independently. Ties keep every winner.
  Strict priority is a modeling choice that precludes compensating a higher
  loss with several lower gains.
* A single possible winner across **all** comparisons is the only basis for
  a recommendation. More than one means the choice stays open. A unique
  winner can still have costs. Inspect `options`, `cost`, `basis`,
  `priority_sensitive`, `tied` and `relevant_unknowns`. A fact is relevant
  only if changing it alone changes the winner set under a fixed order.
  Counts of orders and worlds are not probabilities.

## Checks and limitations

Run `PYTHONPATH=src python examples/value_conflicts.py` and
`python -m pytest -q tests/test_value_conflicts.py` in a development checkout.
At capacity one the synthetic writer can travel under someone else's control
or stay. Tickets are honestly funded in this baseline. The two actions trade
autonomy for closeness. At capacity two, staying and making a supportive
call becomes feasible. This hypothetical call is explicitly rated as preserving
contact. If it requires deception, no unique plan remains. When the writer
controls the trip and ticket provenance is unknown, that fact matters.

The SQLite replay records both directions of an explicit priority, first
individually and then in conflict, sleep, restart and withdrawals. The
16 independently authored scenes separately test arithmetic with fixed,
manually supplied effects and priority edges. All expected sets matched on
the first comparison, four with a unique winner and twelve open. The tests
cover all 156 action permutations across those scenes. A separate symmetry
control swaps the priority in both directions under six action orders and
24 column permutations. These checks do not validate the estimates against
real conversations, the linguistic coverage of the prior reader or the
plausibility of a proposed compromise.
