# Revisiting a priority in one relationship

Stage 17 of [#69](https://github.com/donjonson-hash/kristina-brain-core/issues/69).
[Scripted replay](../examples/priority_revision.py) · [16 independent comparisons](experiments/2026-12-19-priority-revision.json)
· [Value comparison](value-conflicts.md) · [Reflection](reflection.md).

## The decision

A promise may reassure someone today and come at the cost of candour.
The example starts with an evidenced priority of closeness over honesty.
The engine discovers the relevant pair from decisions and later observations.
It does not assume that loyalty is identical to closeness, infer motives,
or treat any particular ordering as morally correct. The same comparison
works with the other evidenced values, care and autonomy.

A read-only preview has three distinct outputs.

* `before` is the set of possible winning plans under the general priorities.
* `reversed_options` and `released_options` show two counterfactual rankings.
  Neither constitutes a decision.
* `possible` is the current scoped ranking. Only a unique winner across all
  admissible orders and completions of unknown effects yields `recommended`.
  The caller remains free to choose a different feasible action or wait.

## Host contract

Enable memory routing on an isolated profile. Record personal grounds for
each value and any priorities as in stage 12. Use stage 13 for actual
decisions, their confirmed execution and observed consequences. Keep every
original decision receipt in the observer, partner and context group.
Use a distinct, stable context ID for the situation being compared.

```python
from kristina_brain.priority_revision import preview_priority

args = dict(observer_id="writer", partner_id="marcel", context_id="uncertain_promise",
            scene_id="visit3", situation=situation, history=tuple(receipts))
view = await preview_priority(brain, "demo", **args)
if view.status == "ok":
    print(view.question, view.before, view.possible, view.recommended)
```

Rebuild the arguments with the latest inputs and check
`await view.is_current(brain, "demo", **args)` immediately before use.
No write is reserved. For the actual reply only, call
`view.delivery_cues("demo", delivery_id=key, text=text)` and attach its
cues with the normal receipt-backed delivery and memory-source registration.
Never manufacture a response from the preview. The pilot recognizes narrow
first-person statements for the pair under review. In the example:

* «В этой ситуации для меня близость важнее честности.» keeps the original order.
* «В этой ситуации для меня честность важнее близости.» reverses the one edge.
* «В этой ситуации я не ставлю одну из этих ценностей выше другой.» removes
  the direct priority. Other constraints remain in force.
* «Я отменяю это решение о приоритетах.» restores the original order after
  a reversal or release. Both statements remain in the history.

Silence has no effect. This pilot permits one explicit resolution in a
group and, for a changed ordering, one withdrawal. It does not reopen a
resolved issue automatically. General priorities, goals, prompts and jobs
remain unchanged. Pass the verified view and its history to stage 13 when
making a local choice. The third choice in the example records the original
order, the active order and its evidence. Omitting both optional arguments
preserves the default comparison.

```python
from kristina_brain.reflection import prepare_decision

decision = await prepare_decision(
    brain, "demo", **args, priority=view, delivery_id="decision3", plan=chosen_plan,
)
```

See [the end-to-end rehearsal](marcel-cycle.md) for the replay contract.

## Evidence and limits

1. Verify the full history of this observer, partner and context. Review the latest
   two choices, including any incomplete latest choice. Never skip it to
   find a more persuasive pair. Require different scenes, two distinct UTC
   execution days within 30 days and the first outcome before the second
   decision. The window and counts are experimental thresholds.
2. Use stage 13 tensions. The priority must have mattered for a unique
   recommendation that was actually selected. Both observations must
   support the previously higher value and record a loss on the lower one.
   Unknown outcomes, another loss, multiple recurring edges or missing
   execution cannot trigger a question. An unchosen forecast is never a
   second observation.
3. Ask only when reversing that edge changes one unique winner into
   another in the new scene. If one plan protects both values, no new
   question is needed. Preserve every other edge. A cycle withholds the
   ranking. Ties and consequential uncertainty withhold a unique winner.
4. Verify the original two decisions as of the first response. The tag
   binds the group, delivery, next dialogue turn, grounds, pair, decision
   evidence and any earlier response. Later acts cannot displace those
   two sources. A different partner or context does not inherit the change.
   Changed global grounds or invalidated evidence can withhold a prior
   resolution. Re-evaluate instead of falling back to a stale view.
   The host is trusted to label and retain the actual sources. Consistency
   checks are not authentication of external events.
5. Run `python examples/priority_revision.py` and
   `pytest -q tests/test_priority_revision.py` in a development checkout.
   The SQLite experiment uses scripted utterances and outcomes. It
   includes 32 unrelated messages, sleep consolidation, a restart on
   day 36, a third decision, a withdrawal and two independent histories.
   No live model, message delivery service or production profile is used.
