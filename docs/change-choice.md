# Should I try something different?

Stage 15 of [#69](https://github.com/donjonson-hash/kristina-brain-core/issues/69).
[Self-model](self-model.md) · [Scripted replay](../examples/change_choice.py)
· [14 independent controls](experiments/2026-12-19-change-choice.json).

This optional read-only module can originate a question about one action
before the character has expressed any wish to change. The output is a
candidate for private deliberation. Only an independently expressed wish
belongs in the stage 14 self-model. No automatic acceptance, goal creation,
delivery, profile changes or production integration occur here.

## How to use it

Follow the stage 14 host contract for the practice, context, observer,
partner, complete set of decision receipts and delivered statements.
The caller supplies a new scene in the same context and the current
feasible actions and forecasts. The host owns the meaning of the four
effects and must independently record actual outcomes. A missed call
alone says nothing about the eventual state of a relationship.

```python
from kristina_brain.change_choice import preview_change

args = dict(**request, history=tuple(receipts), scene_id="next", situation=situation)
candidate = await preview_change(brain, "demo", **args)
if candidate.plan and await candidate.is_current(brain, "demo", **args):
    print(candidate.assessment, candidate.draft)
```

The check repeats the read including scene, scope and evidence. It does not
lock a later write. Rebuild the arguments with the latest inputs before use.
The character may ignore the candidate, choose another plan, close the
question or express a wish through the existing statement path. Never feed
a generated question back as a delivered statement. Record an actual choice
separately with stage 13, even when the candidate and the decision differ.

## Evidence and rules

1. Use the stage 14 window of up to four distinct comparable UTC days within
   30 days. Require the same choice at least three times. A gap between words
   and actions is neither necessary nor sufficient. Exclude forced actions,
   unexecuted plans and old scenes as in stage 14. Reject reused scene IDs.
2. Require current evidence for all four values, unchanged sources and
   priorities for the selected window, a new scene offering both plans,
   complete observations and complete forecasts for both plans. Match the
   recorded choice and execution to the review. Any active or withdrawn wish
   blocks this automatic path. Use stage 14 for an existing wish.
3. **try_change** requires two or more observed losses of the same value
   following the habitual action. For every such value the other plan must
   predict a gain where the base plan does not. It must predict no losses,
   worsen no dimension and win uniquely across the allowed value orders and
   possible worlds, including any third options. If an observed alternative
   in this window lost any value or failed to gain on any target, defer.
4. **keep** requires a repeated gain on at least one value, no observed losses
   for the habitual action, a loss-free forecast for it and a unique win for
   that action. Mere lack of a case for change does not qualify.
5. **defer** carries no plan. The reason distinguishes missing evidence,
   boundaries, previous wishes, ties or trade-offs and counterexamples.
   Results include source IDs for reviewed observations and a separate
   forecast for the proposed plan. The module does not infer causation,
   a feeling or a character trait. These thresholds are pilot choices.

## Closing and reopening the question

Call `boundary_cues` with the stage 14 request, actual delivered `text`
and `delivery_id` in the same way as `statement_cues`. Attach the cues only
to that delivered reply and record its source. Two narrow forms are supported
for the example practice.

* «Я не хочу обсуждать, стоит ли звонить первой, когда мы в разных городах.»
* «Я снова готова обсудить, стоит ли звонить первой, когда мы в разных городах.»

The last valid boundary in this practice and relationship controls only
the automatic question. Reopening is not a wish. It cannot erase a withdrawn
wish. The host must keep the boundary journal available. Missing or erased
history cannot be reconstructed. An invalid entry, reversed time order or
more than 64 boundary records blocks the preview. The mechanism assumes
trusted host tagging and retained sources. It is not a general language parser.

## Reproduce

Run `python examples/change_choice.py` and `pytest -q tests/test_change_choice.py`
in a development checkout. The replay uses three temporary SQLite histories,
scripted utterances and manually specified outcomes. It demonstrates a
refusal across 32 unrelated messages, sleep and restart, an explicit
reopening, a disappointing trial, a wish and its withdrawal, then two
independent controls. No live conversation or remote model is involved.
