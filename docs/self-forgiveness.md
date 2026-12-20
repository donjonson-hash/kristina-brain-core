# Self-forgiveness after a specific act

Stage 22 of #69. See [the example](../examples/self_forgiveness.py) and
[the commitment ledger](promises.md). The principle for this experiment is

> Я могу сожалеть о том, кем я была вчера, и при этом сохранять уважение к той, кем я становлюсь сегодня.

This is a design principle. No such words are attributed to a particular agent.
No message generation, clinical assessment, preference score or automatic recommendation.

Call preview_position with the same inputs as preview_future, the original source ID
and the exact chronological tuple of Statement objects for this one incident.
An eligible stage 21 breach must already exist for the selected partner and topic.
Only an ok position is readable. None means no supported statement on that axis.
It never means refusal. Do not ask for a declaration to fill in missing data.

The host decides which event an explicit first-person statement actually refers to.
Only the narrow standalone phrases in the module are supported. The host retains
the exact text and receipt, serializes delivery, rechecks Position.is_current and attaches
delivery_cues to the actual outgoing statement only. Empty cues mean ordinary
dialogue, with no change to this journal. Record a delivered statement using
reply.<delivery_id> for event and source ID. Never send a new message for the sake
of recording a state. Never expose an internal journal to the other party.
A pause is a conversation preference. Returning to a conversation does not change
the speaker's evaluation of their past. No process here initiates a conversation.

## Considering a return to this topic

Use return_status only when considering this particular incident as a reason for
a new conversation. It does not control unrelated topics or prevent the speaker
from making another statement. Never interpret a lack of statements as consent.

| return_status | Meaning |
| --- | --- |
| unavailable | Missing or invalid record, or no eligible breach. |
| unrequested | No direct preference for discussing the incident. |
| paused | The speaker asked for space. Only their own explicit return changes this. |
| user_requested_space, awaiting_user_turn, awaiting_answer | The speaker reopened the topic but the existing dialogue rules block a proactive follow-up. |
| consider | The topic can be considered. There is no dispatch, instruction or automatic retry. |

Re-read the snapshot before use. Time alone can change an ordinary timed pause
even when the dialogue revision stays fixed. It cannot lift a speaker's own
open-ended pause. The existing conversation state belongs to one scope. Use a
relationship-specific scope for a real conversation. This optional projection
does not change any production scheduling or message delivery policy.

## Evidence and limits

Regret, acceptance, self-forgiveness and willingness to discuss are independent.
A later explicit statement can change one axis while the earlier words remain.
No lapse of time, disclosure by a partner, acknowledgement or remedy can establish
self-forgiveness. No statement in this journal changes a stage 21 record, need for
repair, future options, or another person's attitude. The speaker's intent and
the meaning of words outside the exact forms are not inferred.

The replay checks the source, speaker, act, turn, chronological order, scoped
digest links and both revision numbers. The host remains responsible for authentic
receipts, the link to the act and retaining all exact texts. Each incident has its own
verified journal. Separate deliveries are required for decisions, ideal
entries, negotiation events and personal statements. A receipt reused by the
personal journal and any of those journals invalidates the personal view.
The caller must supply the authentic text. An opaque receipt alone cannot
reconstruct or verify an unrecorded transcript. Failures return no personal position. This is an optional
read-only layer on the stage 21 code. It is not connected to a live agent.

## Reproduce

The five synthetic SQLite stories provide 38 snapshots. One replays the speaker's
pause across a restart. Another shows how self-forgiveness leaves the pause intact
and how the companion's request for time is evaluated after the speaker reopens.

    PYTHONPATH=src python examples/self_forgiveness.py
    python -m pytest -q tests/test_self_forgiveness.py tests/test_promises.py tests/test_future_self.py
