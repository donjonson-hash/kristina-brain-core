# Recurring support requests and the limits of inference

Opt-in pilot for #69. [Clarification](clarification.md) handles the next turn.
This separate view asks which requests have recurred in comparable situations.
It never authorizes a reply or assigns a motive to the partner.

## Query

Use trusted stage 9 forecast tickets with the condition recorded **before**
delivery. Mark observations and any follow-up answer as in stage 10. Use a
fresh scene ID for an independent episode. Keep conditions stable within a
scene. A condition such as urgency must be known to the host at decision time.
There is no emotion classifier or inferred personality label.

```python
from kristina_brain.support_history import preview_support_history

identity = dict(observer_id="writer", partner_id="kris", context_id="phone",
                condition_id="ordinary")
view = await preview_support_history(brain, "demo", **identity)
if await view.is_current(brain, "demo", **identity):
    print(view.current, view.recurring, [item.sources for item in view.evidence])
```

* `current` describes a marked, verified answer on the latest dialogue turn in
  the queried condition, less than one hour old. Use the live stage 10 preview
  for the actual next step. Never fall back to history to override a request,
  interpret silence as consent, or send a message.
* `recurring` describes the last four distinct UTC dates with qualifying
  requests in the preceding 30 days. Keep the last explicit request per
  scene, then the last per date, in journal order. Three matching dates
  suffice, including today's eligible request. The count is descriptive,
  not a prospective accuracy score. A split of two against two yields no
  tendency. Only listen, space and together count.
* An explicit refusal or correction retires earlier evidence across both
  conditions in this partner/context group. The source remains auditable in
  `reset_sources`. Unknown replies and unanswered questions give no vote.
  Time boundaries and frequency thresholds are pilot settings, not calibrated
  facts about human behavior.
* The same scope, observer, partner and context must match. The reader scans
  the whole forecast group (at most 512 rows), replays each strategy with
  the original seal, and checks question/answer linkage, author, source
  revision and active memory zones. The existing host annotations are trusted.
  There is no new store or write path. Incomplete, stale, disabled and
  unverified results expose no tendency. Withdrawal can invalidate later
  forecasts whose original prefix depended on the withdrawn source.
* The upstream Russian reading rules can miss or misclassify requests.
  Repetition can amplify systematic errors. Never treat the view as proof
  of a lasting trait or transfer it to a new condition.

## Replay

Run `PYTHONPATH=src python examples/support_history.py` in a development
checkout. The [script](../examples/support_history.py) covers one answered
clarification, nine direct observations, sleep and a SQLite restart. All
ten days are synthetic. By day 6, ordinary decisions elicit joint discussion
and urgent ones elicit requests for space. On day 7 the current request to
listen takes precedence. The ordinary pattern splits on day 8 and shifts to
listening on day 9. The day 10 refusal clears both histories.

## Separate paired story experiment

The [offline probe](../examples/marcel_probe.py) generates 16 fictional prompts
with two phrasings per combination. This tests which changes could affect a
character's decision. It does not train the partner history.

```sh
python examples/marcel_probe.py > blank.json
cp blank.json filled.json
# Record the original response and the independently assigned choice per trial.
python examples/marcel_probe.py filled.json
python -m pytest -q tests/test_support_history.py tests/test_marcel_probe.py
```

Restore the same pre-decision memory and generation settings before each
trial. Send only that prompt in an isolated copy. Keep the same model version,
decoding parameters and seed if supported. Record the spoken explanation
verbatim separately from the choice. Keep other proposals, requests for
information and missing evidence distinct from refusals. Do not persist the
fictional trials to the live character's history.

| Pair contrast | Factor changed |
| --- | --- |
| AC, BD, EG, FH | earned vs stolen ticket money |
| AB, CD, EF, GH | safe vs personally risky flight |
| AE, BF, CG, DH | independent vs externally controlled plans and return |

Only matching binary choices across both phrasings permit the corresponding
pair comparison. The overall pattern requires all eight cells. A single
yes-to-no transition identifies sensitivity in that comparison, possibly an
interaction. Check the full pair table. Reversed effects are flagged. An
unchanged choice leaves motives unresolved. Money provenance may also affect
trust and perceived personal risk. Health risk is only one proxy for
self-protection. No outcome proves a moral principle or reconstructs the
cause of a previous decision. Tests use synthetic policies only.
