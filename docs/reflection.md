# After a decision

Stage 13 of [#69](https://github.com/donjonson-hash/kristina-brain-core/issues/69).
[Previous choice model](value-conflicts.md) · [SQLite replay](../examples/reflection.py)
· [16 synthetic cases](experiments/2026-12-19-reflection.json).

## What is being tested

Can a character recognize the cost of a decision, distinguish it from a
missed opportunity, and soften an earlier rule in a later, comparable
situation? This is an opt-in experiment. The reflection module reads the
journal without rewriting convictions, scheduling work or sending messages.

### Host protocol

1. Before delivery call `prepare_decision` with the stage 12 situation, the
   actual selected plan, observer, partner, context, scene and a fresh
   delivery ID. A feasible choice may differ from the recommendation.
   For a [local priority](priority-revision.md) supply both the current
   `priority` view and the same `history` used to prepare it.
   Keep the resulting `Decision.model_dump_json()` in the host journal.
   It freezes the chosen forecast, feasible alternatives, priority evidence
   and which priority edges were decisive. Restore that same snapshot with
   `Decision.model_validate_json(...)`. Never reconstruct it from the outcome.
2. Recheck `await decision.is_current(brain, scope, situation)` immediately
   before use. Serialize delivery at the host. On an accepted statement
   attach `decision.delivery_cues(scope)` to the actual assistant reply and
   record its receipt-backed memory source. A statement alone is unexecuted.
3. An independent partner or world observer specified by `partner_id` must
   confirm the act in a later observation using
   `decision.execution_cues(scope, executed=actual_plan)` and kind
   `confirmed`. Use a different event for each later observed or confirmed
   outcome with `decision.outcome_cues(scope, effects=effects)`. Bind all
   three roles to the same decision and scope. Allow unrelated turns in
   between. Use a new decision for a changed plan. Never label an unchosen
   alternative as an observation.
4. Call `review_decision(brain, scope, decision)` and check
   `await review.is_current(brain, scope, decision)` before use. Missing
   sources, wrong participants, invalidated interpretations, a changed
   snapshot or invalid chronology suppress appraisal. Inconsistent known
   outcomes return `conflict`. Duplicate confirmations of execution invalidate
   the join. Repeated identical outcome values have no extra weight. Review
   checks all linked pages and rejects future-dated evidence. The host owns
   attribution, scoring and trustworthy delivery. The digest detects
   mismatches and does not authenticate a dishonest source.

### Signals

Use the stage 12 columns autonomy, honesty, care and closeness. Values are
+1 for support, 0 for no change, -1 for loss and None for unknown.
New observations can fill missing columns. Comparisons of expected with
observed outcomes use only jointly known columns. The words regret and
satisfaction name deterministic signals, without claims of subjective feeling,
causality or the benefit of taking a different path.

| Confirmed result | Signal |
| --- | --- |
| No outcomes yet | pending |
| Any remaining gaps | partial |
| Both support and loss | mixed |
| Support without loss | satisfaction |
| Loss without support | regret |
| Four neutral outcomes | neutral |

A missed alternative must have been feasible at the original decision.
Its complete **forecast** must have been at least as good in every column
and better in one or more than the original **forecast**. The actual outcome
plays no role in this test. Even a superior forecast is only a possibility.

### Next time

`draft_intention` proposes what to check next after a complete loss or
shortfall. Partial evidence and silence yield no draft. The replay models a
separate accepted first-person commitment, then uses the existing
`remember_intention` API. The host confirms a matching topic, partner and
a new occasion for that specific review. A generic mention of a trip is
insufficient. Recall is distinct from completion. Only a fresh verified
target event permits completion via `resolve_intention_memory`. The reminder
is an independently expressed intention. If withdrawn, close it through the
existing withdrawal path. No automatic adoption or dispatch occurs.

`reconsider` checks the latest two marked decisions in one context, distinct
scenes, the same underlying evidence and full observations before testing a
new scene. The first result must predate the second choice. Both earlier
plans must have been uniquely recommended. A priority qualifies only if
removing that edge changed the possible winners at each past choice, a
different plan had traded the higher value for more of the lower one, and
both actual results supported the higher value while harming the lower one.
The pilot omits that edge for a second comparison only. It never asserts the
reverse priority. Recheck the current comparison before use. Two cases are
an experimental threshold, not a learned probability. The host must supply
meaningfully comparable scene and context IDs.

### Replay and controls

Run `PYTHONPATH=src python examples/reflection.py` and
`python -m pytest -q tests/test_reflection.py` from a development checkout.
In the synthetic story, the writer stays, retains autonomy and sees less
contact. Twice. The original preference for staying is reopened. With time
for a supportive call in a later scene, staying and calling is the sole
remaining recommendation. The result persists across consolidation and
SQLite restart. A control where a feasible call was recommended but ignored
does not count against the priority.

The first comparison matched all 16 independently annotated sets of signals
and superior prior forecasts. These cases test the arithmetic on supplied
vectors. They do not test automatic reading of speech, real emotions or
attribution of consequences. No live character was evaluated.
