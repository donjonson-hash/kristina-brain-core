# One clarification after a forecast miss

Opt-in experiment for #69. The host can request one neutral Russian question
when [forecast review](forecast-review.md) cannot explain a surprising reaction.
The answer guides the current turn only. The engine does not send messages,
infer a motive, rewrite a conviction or learn a second outcome for the action.

## Host contract

See [the complete SQLite example](../examples/clarification.py). Use stable
observer, partner, context and scene IDs. The original action and the question
need separate unique delivery receipts. Enable memory routing and preserve
source identity, chronological order and an unbroken sequence of turns.

1. Prepare and record the original forecast and the delivered action as in
   forecast review. On the actual partner observation, append
   `response_cues(scope, **identity, text=observed_text)` to the ordinary
   consequence cues. Here `identity` contains the four IDs above and the
   original `delivery_id`. Supply the real message body from trusted host
   input. Cues are host annotations and do not authenticate the text.
2. Evaluate `view = await preview_clarification(brain, scope, **identity)`.
   A direct request, refusal or opaque reply bypasses the question. Only
   a narrow list of explicit, unresolved signals such as “Я ожидал от тебя
   другого” can open the gate. The latest verified forecast must have an
   uncertain diagnosis and the observed objection or other response must
   have had probability at most 0.20. This is an experimental threshold.
   Proactive restrictions, repeated questions and a closed scene veto asking.
3. Serialize delivery per scene in the host. Recheck
   `await view.is_current(brain, scope, **identity)` immediately before use.
   A preview is not a lock. For an accepted delivery of exactly
   `view.question`, record `question_cues(scope, view, delivery_id=qid,
   text=view.question)` and the matching reply source. No delivery means
   no record. Silence yields `waiting` without a reminder.
4. Mark only the immediate observed answer with
   `response_cues(scope, **(identity | {"delivery_id": qid}), text=answer)`.
   Keep both question and answer free of forecast cues. Query the preview
   again with the **original** identity. Require a current, verified view.
   A missing, ambiguous, misattributed, stale or expired link supplies no draft.

| Answer reading | Next step | Optional draft |
| --- | --- | --- |
| together | discuss alternatives, leave the choice to the partner | yes |
| listen | be present without advising | yes |
| correction | acknowledge the misunderstanding | yes |
| space | step back | none |
| decline | stop | none |
| unclear | hold | none |

The question is fixed. Recognition uses bounded Russian rules. A local request
to discuss a decision is compatible with the partner keeping the final choice.
It establishes neither a long-term preference nor the cause of the earlier miss.

## Replay

From a checkout with development dependencies installed, run
`PYTHONPATH=src python examples/clarification.py` and
`python -m pytest -q tests/test_clarification.py`. The example seeds 24 earlier
responses, registers one unexpected objection, records a question and runs
sleep consolidation. Each answer starts from its own reopened database copy.

The [synthetic panel](experiments/2026-12-19-clarification.json) records
`expected`, the first prediction on each batch (`first`) and the regression
target after rule changes (`actual`). Each batch used a different starting
version. Only the first pass preceded inspection of that batch.

| Batch | First pass | Final replay |
| --- | ---: | ---: |
| C | 13/24 | 24/24 |
| H | 16/30 | 30/30 |
| T | 14/24 | 23/24 |
| B | 14/20 | 20/20 |
| F | 20/30 | 26/30 |

Batch F initially had nine abstentions on explicit requests and one wrong
classification. F29 asked to be heard without comments and was read as a
refusal. After tuning, 123/128 match on the known examples. T09, F02, F15,
F16 and F24 still abstain. All 30 refusals yield stop with no further prompt.
This panel tests answers to one scripted question. It does not measure
real-world comprehension or the accuracy of deciding when to ask.
