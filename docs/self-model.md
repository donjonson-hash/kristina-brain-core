# A situated model of one's own actions

Stage 14 of [#69](https://github.com/donjonson-hash/kristina-brain-core/issues/69).
[Decision receipts](reflection.md) · [Replay](../examples/self_model.py)
· [20 manually labelled histories](experiments/2026-12-19-self-model.json).

Three independent questions guide this opt-in, read-only pilot.

* What does the character explicitly say she usually does?
* When she actually had both options, what did she do?
* What does she explicitly want to learn to do?

The module compares a single observable practice in one relationship and
context. It cannot establish a motive, trait, diagnosis, inner experience
or a global identity. No personality profile, production prompt, goals,
messages or background activities are changed.

## Host contract

Use an isolated profile with memory routing. Register the two comparable
plans and affirmative Russian forms for one practice. The host owns the
meaning of these labels and confirms that the condition holds. In this
example, call means initiating the call, and staying means the two people
are in different cities. A call says nothing about how the relationship
subsequently develops.

```python
from kristina_brain.self_model import (
    Practice, practice_context, preview_opportunity, preview_self_model, statement_cues,
)

practice = Practice(("stay", "call"), ("stay",), "звоню первой",
                    "звонить первой", "когда мы в разных городах")
request = dict(observer_id="writer", partner_id="marcel", context_id="apart",
               practice=practice)
context = practice_context("demo", "apart", practice)
```

1. Use the derived `context` as the stage 13 `context_id` **before** preparing
   each decision. This binds both the plan pair and the description. Keep
   original decision JSON receipts. A different interpretation requires
   new decisions. Do not relabel old conversations.
2. For separate self-statements, use the original request and
   `statement_cues("demo", **request, delivery_id=receipt, text=text)` on
   the actual accepted reply and record its matching source. The grammar
   recognizes only complete, explicit first-person forms. Statements by
   another person, quoted text, questions and unrecognized forms give no
   votes. The host must faithfully supply the delivered text. Cue hashes
   protect joins, not authenticity.
3. Call `view = await preview_self_model(brain, "demo", **request, history=tickets)`
   with the complete tuple of decisions for the practice. Recheck
   `await view.is_current(brain, "demo", **request, history=tickets)` before use.
   The pilot refuses truncated, stale, contradictory or invalidated evidence.
   It checks every page of statements and decisions for this practice group.
4. Use `preview_opportunity` with the same arguments plus a new `scene_id`
   and a current stage 12 `situation`. An experimental proposal is shown
   only if both choices are still feasible and the target remains a possible
   winner under the character's evidenced values. Re-evaluate at use time.
   This process never adopts a goal or treats its proposal as an action.

## Evidence and direction of change

| Statement form in the demo | Independent effect |
| --- | --- |
| Я обычно звоню первой, когда мы в разных городах. | Says she usually initiates |
| Я обычно не звоню первой, когда мы в разных городах. | Replaces only the self-description |
| Я хочу научиться звонить первой, когда мы в разных городах. | Expresses an aspiration |
| Я отказываюсь от цели звонить первой, когда мы в разных городах. | Withdraws that aspiration |

Both affirmative and negative forms are supported. To retract the specific
self-description, use “Я больше не считаю, что обычно звоню первой, когда мы
в разных городах.” A withdrawal targets the corresponding polarity only.
The latest accepted position of each kind wins. Nothing silently rewrites
either position. An unrecognized statement is not a withdrawal.

Only a confirmed execution with a real alternative counts. Pending
consequences are fine. Losing closeness does not establish that a call
was skipped. Ignore unavailable choices, other plans, and unexecuted
statements. Take the last qualifying decision per scene and per UTC date
in the preceding 30 days, then up to four such dates. Temporal inversions
in declarations and decisions invalidate the view. Three matching dates
support a tendency. With fewer than three observations the result is
insufficient. Other splits are variable. These thresholds are pilot
assumptions, not estimates of a human trait.

A self-description gap alone never creates a goal. A stable tendency that
differs from a current explicit aspiration yields a draft. If the pattern
becomes variable the draft is withheld. The aspiration itself remains.
Progress shows matches to that aspiration only for choices made after its
statement in the current window. Even three new matching choices cannot
change the stored self-description. Only a new statement can do that.

## Evaluation

Run `PYTHONPATH=src python examples/self_model.py` and
`python -m pytest -q tests/test_self_model.py` in an installed development
checkout. In the synthetic example an impossible call is excluded. Three
skipped calls expose a discrepancy. The character corrects her description
and separately expresses an aspiration. After 32 unrelated messages, sleep
and a SQLite restart, the draft is still grounded. Three later calls change
the pattern before the final self-description catches up.

The independently prepared 20-case panel checks pattern, discrepancy and
goal eligibility from supplied labels. All three fields matched for all
20 cases on the first run. The text summaries provide context, not input to
a general language classifier. Separate tests cover journal integrity,
time order, withdrawal, changing behavior and decision constraints.
