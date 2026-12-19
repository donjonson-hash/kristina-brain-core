# Revisiting a belief without erasing its history

Stage 16 of [#69](https://github.com/donjonson-hash/kristina-brain-core/issues/69).
[Replay](../examples/qualification.py) · [16 control histories](experiments/2026-12-19-qualification.json)
· [General beliefs](convictions.md) · [Voluntary change](change-choice.md).

## What changes

The general reader already recognizes an outright reversal after two
independent contrary conclusions. This opt-in reader instead handles an
exception to one narrower rule. It distinguishes three claims.

* Valuing communication supports the closeness dimension in decision reviews.
* Believing that closeness requires initiating the call is a **separate**
  proposition. Require two distinct personal grounds for that exact rule.
* Allowing an exception when a particular partner asks for time requires
  the character's own delivered conclusion in that particular context.

A pause means not initiating this call. It says nothing about all other
contact. The host identifies the partner, what both plans mean and when
the condition holds. No automatic detection of someone's request, real-world
causality or motive is implied.

## Host contract

Use the normal isolated memory-routing profile. Register delivered personal
conclusions with `infer_convictions=True` and record their sources. Use
`qualification.RULE` for the exact supported proposition in this pilot.
The [self-model contract](self-model.md) applies to the complete receipt
history. Bind the condition before preparing any decision. Never relabel
earlier scenes. Record each execution and subsequent observation separately.

```python
from kristina_brain.qualification import preview_qualification
from kristina_brain.self_model import Practice, practice_context

practice = Practice(("stay", "call"), ("stay",), "звоню первой", "звонить первой",
                    "когда он просит дать ему время")
request = dict(observer_id="writer", partner_id="marcel", context_id="space",
               practice=practice)
decision_context = practice_context("demo", "space", practice)
# Use decision_context when preparing the stage 13 receipts.
args = dict(**request, history=tuple(receipts))
view = await preview_qualification(brain, "demo", **args)
if view.status == "ok":
    print(view.local_rule, view.question)
```

Before using a view, recheck `await view.is_current(brain, "demo", **args)`
with current receipts and inputs. A preview does not reserve the next turn.
Only on actual delivery, use `view.delivery_cues("demo", text=text, delivery_id=key)`
with that exact reply and register its receipt-backed memory source. The
host must authenticate and retain these sources and tag only the delivered
text. The supported responses in the example are:

* «Когда он просит дать ему время, я могу не звонить первой и сохранить близость.»
* «Когда он просит дать ему время, я по-прежнему считаю важным звонить первой.»
* «Я отменяю исключение для случаев, когда он просит дать ему время.»

The first two are available only at a supported question. The third
withdraws an existing exception. Silence makes no transition. This pilot
covers one deliberation per binding and an optional withdrawal. It does
not repeatedly solicit a decision after retention or withdrawal. It never
generates a delivered reply, changes a goal, updates a forecast or overrides
the global reader. Consumers must explicitly consult the local view.

## Evidence and history

* Start after the established rule. Use the last four comparable UTC days
  within 30 days, one confirmed act per scene and day with both options
  available. Verify that each receipt used the current closeness grounds.
  An unavailable receipt, invalid time or conflicting observation withholds
  the relevant result. A closed stage 15 topic or an existing or withdrawn
  stage 14 wish suppresses a new question.
* Unknown outcomes take precedence. A loss on another value also blocks
  the comparison. Require two calls and two pauses. If closeness declined
  after both calls and increased after both pauses, ask a question. The
  opposite pattern supports the original rule. Otherwise leave it open.
  These conservative pilot thresholds do not estimate an effect size.
* `grounds` contains both original (statement, experience) source pairs.
  `steps` links the character's later reply to the four decisions, actual
  executions and observed results, including after the live window expires.
  A consistency tag binds each step to the delivery, expected turn, practice,
  prior step, grounds and evidence. This is a consistency check within a
  trusted journal. A new version of the grounds or changed evidence can
  withhold an old exception. The caller must not treat missing evidence
  as withdrawal. After a verified withdrawal, both steps remain available.
* Run `python examples/qualification.py` and
  `python -m pytest -q tests/test_qualification.py` in a development checkout.
  The SQLite replay uses scripted utterances, preassigned effects and no
  remote service. It spans 32 unrelated messages, sleep consolidation, a
  restart on day 36, two scope controls and three independent histories.
