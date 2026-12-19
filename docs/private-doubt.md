# The right to question a choice

[One decision cycle](marcel-cycle.md) · [Offline example](../examples/doubt.py)

The speaker can ask whether a choice was right, question a principle behind it,
leave either question unanswered, set it aside or return to it. One verifiable
decision is enough. A demonstrated loss, prior failure and second similar
experience are all optional. The threshold for changing a shared ranking or
inferring a pattern stays independent.

```python
from kristina_brain.doubt import preview_doubt

args = dict(decision=receipt, observer_id="writer", partner_id="kris", context_id="trip")
view = await preview_doubt(brain, "demo", **args, journal=notes)
if view.status == "available":
    print(view.chosen, view.options, view.priorities)
```

A read creates no note. If the speaker elects to record a thought, the host
can use `view.note(note_id=..., text=..., focus="choice")`. For a question
about a principle use `focus="principle"` with an edge from `view.priorities`.
Use the optional `drawn_to` field only for an expressed wish. A plan may
be attractive without being chosen. No wish is inferred from the circumstances.
An imagined outcome belongs in `imagined`, paired with an original
`alternative`. This text stays outside the observation stream.

- Start with `open`. The thread may stay open indefinitely. A later note can
  record `stand_by`, `would_change`, `set_aside` or another open question.
  The status describes the latest note. Earlier questions remain visible.
- `view.without_priority(original_situation, edge)` drops just that comparison
  for a private exercise. It reuses the original options, estimates and
  capacity. It reports possible winners. It cannot reveal what would actually
  have happened, replace a principle or change an existing obligation.
- An independent subsequent decision uses a fresh scene and delivery ID.
  A changed intention, a recorded reply and confirmed execution are separate.
- Save the entries using `DoubtEntry.model_dump_json()` in a private host
  journal. Restore each with `DoubtEntry.model_validate_json()` in order.
  Keep that journal apart from conversation logs, prompts, shared memory and
  exports. The example uses temporary plaintext files. Only metadata appears
  in its output. Access control and retention belong to the host.
- Replay verifies the original decision, speaker, partner, context, time,
  sequence and identity. Identical retries have one effect. An incomplete or
  inconsistent chain yields no notes. The host must supply its complete
  journal. The chain cannot detect a withheld suffix or authenticate an author.

## Rehearsal

Run `python examples/doubt.py`. All words, events and choices are scripted.
The speaker stays and is later incarcerated in this fictional example. There
is separate evidence of less frequent contact. No causal relationship to the
sentence is inferred. The alternative future remains unknown.

On day 40 a private question survives restart. Leaving out the priority of
autonomy over closeness allows both staying and leaving. Three continuations of the same wish are possible. The question can
stay open, the speaker can stand by the first choice, or she can say she
would now choose differently. Only the third journal is continued here. A year after the original choice a
different invitation arrives. The recorded answer differs from the
recommendation. Reopening both decisions verifies the first choice and
keeps execution of the second unconfirmed.

Run `python -m pytest -q tests/test_private_doubt.py tests/test_doubt_replay.py`
to check the two histories, including the case of a statement with an
unconfirmed act. The feature is opt-in. It does not prompt a live model.
