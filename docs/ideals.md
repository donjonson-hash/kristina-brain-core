# A possible future self

Stage 19 of [#69](https://github.com/donjonson-hash/kristina-brain-core/issues/69).
[SQLite replay](../examples/ideals.py) · [20 control histories](experiments/2026-12-19-ideals.json)
· [Observed tendencies](tendencies.md) · [Decision evidence](reflection.md).

This optional reader keeps a proposed direction, the character's own
formulation, an unwanted future, and specific commitments separate.
A character may name a new ideal without having exemplified it, decline
the idea, accept herself, revise the wording or withdraw the ideal.
No messages, scheduled actions, goals, priorities or profile changes are
generated. Only the explicitly supplied journal is considered.

## From experience to a question

Review all six unordered pairs among autonomy, honesty, care and closeness.
Stage 18 verifies the complete scoped set of stage 13 receipts. A stable
trait is not a prerequisite for imagining an unfamiliar combination.

1. For one pair, find opposite confirmed choices on different UTC dates in
   different contexts. For each, require the chosen plan to have forecast
   +1 and −1 on the pair, the opposite forecast to have been available,
   no joint +1/+1 forecast, complete observations confirming those effects
   and no other observed loss. Neither event alone is enough.
2. If any confirmed execution has a missing observation, defer a possible
   direction. With sufficient evidence, generate an infinitive draft and
   a question. No raw answer, mandatory direction or selected pair is
   provided to discovery. Unknown relevant forecasts also block a comparison.
3. A confirmed joint gain without other losses shows the combination has
   occurred, even if another episode is pending. A forecast alone never
   establishes this. A joint gain at a third value's expense does not
   qualify. All retained receipts are used. An absent example does not
   establish that the character has never acted this way elsewhere.
4. The signal describes only the two measured effects. It cannot establish
   that the character attained her personal ideal, or that the ideal is
   equivalent to a draft. The reader never infers a preferred identity
   from a rejected one.

## Host contract

Use one memory-enabled scope and an authenticated observer. Preserve every
original decision ticket as in stage 13. Retain an exact mapping from
delivery ID to the text of **tagged** replies in the host's private journal.

```python
from kristina_brain.ideals import preview_ideal

args = dict(observer_id="writer", decisions=tuple(receipts), writings=words)
view = await preview_ideal(brain, "demo", **args)
if view.status == "ok":
    for direction in view.suggestions:
        print(direction.question, direction.evidence)
    if view.active:
        print(view.active.text)
```

Rebuild the arguments with current inputs and check
`await view.is_current(brain, "demo", **args)` before use. No turn is
reserved. Generate `view.delivery_cues("demo", observer_id="writer",
delivery_id=key, text=text)` only for the actual first-person reply.
Attach those cues at delivery and register its matching source. If tags
were attached and delivery succeeded, persist `words[key] = text`.
Do not tag a proposed phrase, someone else's words or a quotation.
The host is responsible for authenticity and delivery. The cue index
contains scoped markers and consistency tags. Free text stays in the host
journal and the caller's view. Do not log these views indiscriminately.

## Wording and history

This pilot accepts narrow standalone Russian forms. It has no general
narrative parser. Keep qualifications and conditions verbatim. Never
split one delivered message into multiple fictitious journal entries.

| Example or prefix | Interpretation |
| --- | --- |
| «Мой идеал — …» or «Я хочу стать …» | Personal wording, including a direction the system never proposed. Requires no active ideal. |
| «Теперь мой идеал — …» | Replace the current formulation, retaining the earlier version. |
| «Я не хочу стать …» or «Я не хочу быть …» | A separate boundary. Ambiguous references stay unresolved. |
| «Я снимаю эту границу.» | Clear the current boundary, retaining its history. |
| «Я не хочу иметь идеал.» | Leave no active ideal and pause suggestions. |
| «Я принимаю себя такой, какая я есть.» | Pause suggestions when no ideal is active. Does not cancel an existing ideal. |
| «Я отказываюсь от своего идеала.» | Withdraw the active ideal and pause suggestions. |
| «Я снова хочу подумать о своём идеале.» | Explicitly reopen a paused question without adopting the draft. |
| «Я обещаю …», «Я не обещаю …», conditional actions | Preserve separate statements. No inference that an action occurred. |

An independent new formulation can end a pause. A refusal, withdrawal
or later change of mind never silently retracts a promise or removes a
boundary. Suggestions alongside a past reply show its context, with no
automatic semantic link to the author's words. Replay uses the observations
available at that exact dialogue turn, including partial outcomes. A changed
turn, altered wording, missing receipt, future observation or invalidated
source can withhold the result. Up to 32 tagged replies and the stage 18
journal limits apply. This is a bounded experiment, not a permanent ledger.

Run `python examples/ideals.py` and `pytest -q tests/test_ideals.py` in a
development checkout. The scenario uses synthetic utterances, 32 intervening
messages, sleep consolidation and a SQLite restart on day 100. No live
dialogue or external model is involved.
