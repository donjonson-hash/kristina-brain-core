# Revisiting a given word

Stage 21 of #69 extends [the future comparison](future-self.md). The engine preserves
the initial statement even after an agreed change. See [the SQLite replay](../examples/promises.py)
and [22 transition cases](experiments/2026-12-19-promises.json).

See [one composite reply](marcel-cycle.md) for the isolated rehearsal with multiple independently verified clauses.

## Which commitment is in force?

| Evidence | Effect on this one promise |
| --- | --- |
| A new preference, a statement of inability or silence | The original duty stays in force. |
| Explanation of a change | Preserve the explanation. Fulfillment or release still requires separate evidence. |
| Offer an alternative or ask to be released | Record one open request. The existing duty remains. |
| The speaker withdraws or the recipient declines | Close that request only. |
| The recipient explicitly accepts the exact open request | Substitute its unconditional term or release the speaker. The original remains in history. |
| The recipient confirms the triggering event | The conditional term is now due. A forecast cannot do this. |
| The recipient confirms performance | Mark this version kept and close any unanswered request. |
| The recipient confirms that the performance window was missed | Mark this version breached. Do not recast a missed action as a future task or accept retroactive consent. |

A missed one-off obligation leaves the set of achievable future requirements.
Inspect **records** alongside the path comparison. An empty **prior** can mean
performance, release or a missed opportunity. It does not imply a clean history.
The recipient can report an impact and the speaker can acknowledge responsibility
in either order. Only then may the speaker propose repair (acknowledgement is
required, a separate impact report is optional). A proposal is not performance.
Only confirmation from the original recipient targeting that remedy records repair.
Even then the breach remains visible. Nothing infers forgiveness, blame, damages
or restored trust. These are attributed reports, not an adjudication of disputed facts.

## Integration

1. Retain the [stage 20](future-self.md) journals and supply **events** as a chronological
   tuple to preview_future and View.is_current. Include all revision events in this
   observer's scope, including other topics. The empty default is valid only before
   any such event. Keep the exact original words and Pledge unchanged.
2. Use View.records for the selected partner and topic. For one Record, targets()
   gives the permitted event types and exact source IDs. Event.origin always names
   the original statement. Event.target identifies a specific version, request,
   breach or proposed remedy. An accepted change uses the acceptance source as its
   new version. A new offer cannot overwrite an unanswered one.
3. Match a single attributed statement using the narrow forms in the example.
   The host must verify what was actually said, the explicit reply reference and
   any replacement action. Never infer a target from recency or silence. The
   example scripts both sides. They do not generate actual recipient consent.
4. Serialize writes per scope. Recheck is_current with fresh inputs. Pass the
   exact Event to View.event_cues before recording the corresponding source.
   Empty cues mean the event must not be registered as a transition. Preserve
   unrelated language in ordinary dialogue. Only append a journal entry after a
   successful write. Speaker events use reply.<delivery_id> as event and source
   ID, a delivered statement and its own delivery receipt. Recipient events use
   the receipt's event ID as source ID and a confirmed observation by that partner.
5. Recompute the preview. Only status ok exposes options. Existing comparisons
   now use the effective terms for this partner and topic. Nothing sends messages,
   schedules tasks, imposes a decision or changes a real user's data.

A scope-specific cue binds the observer, pledge, recipient, topic, original text,
source and turn through its preceding link. Each new link includes the exact
event and previous chain. Opaque cue digests detect inconsistent replay, not
malicious hosts. Full indexed history, author, channel, source ordering, timestamps
and both revisions are checked. Missing, reordered, postdated or substituted
entries never yield a partial decision. Each page resumes after the last revision
and source ID already read. An open obligation can originate on any page. Host applications
must retain the original journals and correct metadata across restarts.

This prototype supports single-window commitments, one replacement action per
offer, one impact statement and one repair sequence per breach. Only unconditional
replacement terms are supported. Host annotations supply the meaning of terms,
feasible paths and event references. There is no free-form dialogue parser,
automatic deadline detection, forced disclosure or third-party arbitration.

## Reproduce

From a checkout with dev extras installed, run

    python -m pytest -q tests/test_promises.py tests/test_future_self.py
    PYTHONPATH=src python examples/promises.py

Eight synthetic stories share the theatre setting. One includes 30 simulated
days of silence. Another retains a breach, a reported loss and a confirmed repair
after 32 unrelated messages, consolidation and an SQLite restart on simulated
day 100 with the host journal restored.
