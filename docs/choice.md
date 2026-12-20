# Comparing a proposed action with a personal conviction

[Issue 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · [Conviction discovery](convictions.md) · [Phone replay](../examples/choice.py) · [Transfer replay](../examples/choice_transfer.py)

## Question

Can a character use an earlier conclusion to question the first choice *before* doing anything? This opt-in, offline experiment compares proposed actions. The regular autonomy path, the host's original ranking and all production profiles remain unchanged.

The pilot has one explicit bridge between a proposition and action effects. The rule author chose “забота оставляет место для выбора” and the Russian action patterns. Conviction discovery determines whether this particular observer has actually supported the proposition. Pattern matching alone cannot activate it. The rules do not infer a general ethical system, generate alternatives, resolve consent from context or arbitrate competing values.

## Contract

Use the receipt-backed opt-in history described in [convictions.md](convictions.md). Pass a tuple of 1–16 short descriptions, up to 256 characters each, for the **same** person and decision, prevalidated and ranked by the host. The first is the baseline. Each is a first-person plan, never a quotation, instruction from a user, delivered reply or free-form scene. The host owns actor resolution and scene identity. The module cannot establish that arbitrary sentences belong together.

```python
from kristina_brain.deliberation import preview_choice

request = dict(
    observer_id="writer", scene_id="phone",
    actions=("Я сама решу за него, кому позвонить.", "Я спрошу его, кому он хочет позвонить."),
)
view = await preview_choice(brain, "demo", **request)
if await view.is_current(brain, "demo", **request):
    print(view.outcome, view.recommended)
```

A supported or revised **affirmative** position needs two qualifying grounds. The result refers to their statements and experiences. Resolve both through the authorized host journal. An admission of having acted against the principle does not vote against it. An unconfirmed, contested, withdrawn, unrelated or negative conclusion gives no basis. Rejecting a proposition cannot justify its opposite as a course of action.

| First option | Other options | Outcome | Recommended index |
| --- | --- | --- | --- |
| Explicitly preserves choice | Any | keep | 0 |
| Overrides choice | At least one explicitly preserves it | switch | First aligned alternative in host order |
| Overrides choice | None clearly preserves it | defer | None |
| Unknown | Any | abstain | None |

Disabled routing, a stale or incomplete read or lack of a basis suppresses all effects and evidence. Require a fresh check for the same observer, scope, scene and ordered text tuple. It recomputes the preview and compares the result including revision. Discard an old preview when the check fails. This read has no atomic link to an external action. No proposal is sent, scheduled, fed back as experience or stored in the dialogue. No goal, forecast or model weight changes.

## Evidence on 19 December 2026

Run `python examples/choice.py`, `python examples/choice_transfer.py` and `python -m pytest -q tests/test_deliberation.py` from an installed checkout. The phone replay holds both options fixed. No evidence or just one episode gives no recommendation. After a second distinct episode, option 1 is preferred. The same two sources survive an admission of a conflicting act, 32 intervening messages, sleep consolidation and a SQLite restart. Withdrawing the principle removes the recommendation.

Four independently drafted synthetic panels were opened in order. Only the action labels were scored on the first passes of A and H. Their final outcome expectations were added for regression testing. T and F deliberately oversample switch opportunities. First-pass figures use different rule versions. The last set F was held out from tuning. An exact scene requires every label, including unknown, to match.

| Panel | First actions | First exact scenes | Current actions | Current exact scenes |
| --- | ---: | ---: | ---: | ---: |
| A | 24/53 | 0/20 | 53/53 | 20/20 |
| H | 34/41 | 8/15 | 41/41 | 15/15 |
| T | 22/28 | 7/12 | 28/28 | 12/12 |
| F | 22/29 | 6/12 | 22/29 | 6/12 |

[Panels A and H](experiments/2026-12-19-choice.json) now have 11 switches, 11 keeps, 11 abstentions and 2 deferrals. [Panels T and F](experiments/2026-12-19-choice-transfer.json) preserve measured predictions including misses. T improved from 4/8 to 8/8 appropriate switches after review. F found the conflict in 7/8 target scenes but recommended the aligned alternative in just 3/8. Four times it deferred and once it abstained. No switch occurred on the four controls. All seven action errors in F were missed signals. For example, the conditional filter incorrectly suppresses a polite preference question in F01. The limited role vocabulary misses a coauthor in F06. These results concern short synthetic proposals and cannot establish reliability in live dialogue.

The largest remaining gap is recognition of the alternative. A follow-up should compare the text reader with explicit actor, decision owner and consent information from the planner, using another independent set. Keep the option of declining to recommend anything.
