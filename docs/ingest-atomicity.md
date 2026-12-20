# One incoming event, one committed observation

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · A1

For `BrainEngine.ingest_message`, the identity of an input is its relationship
(`scope_id`) and its stable `event_id`. Preserve both when retrying after a
timeout, a lost response or a restart. A shared `affect_scope` does not combine
the event IDs of different conversations.

- A successful commit publishes the event receipt with the dialogue turn,
  character binding, game hour, emotions, modes, contact times, world anchor,
  pending work, learning changes, energy and neural graph changes made by that call.
- An identical replay returns `duplicate=True` and `event_applied=False`. It
  does not replay the original response. It cannot reset a newer clock or binding.
- A different input hash under an already committed key raises `ValueError`.
  Two distinct event IDs with the same words are two independent events.
- A failure before commit rolls back the receipt and the effects together.
  If cancellation races commit, retry the same key. A committed receipt is
  never deleted by error recovery. An uncommitted event can be applied again.

## Storage and concurrency

The bundled SQLite and PostgreSQL stores expose the optional
`AtomicIngestStore` capability. SQLite uses one writer transaction and pins
the connection to the owning task. PostgreSQL reuses a single connection,
with transaction-scoped advisory locks on the relationship and shared affect
in sorted order. Component locks are acquired before the connection in the
same order as sleep. Other tasks cannot join a transaction by inheriting context.

The schema change is additive. The new `brain_appraisal_claims` table coordinates
model calls outside the write transaction. Claims expire after 300 seconds
of real time. A concurrent evaluator waits with backoff and rechecks the
receipt. Only the claim's owner may release it. A model call can repeat after
an interrupted attempt or lease expiry. Its cost cannot be rolled back.
The durable event key still permits only one committed observation.

## Boundaries

Third-party stores without the optional capability retain the previous
reservation and release behavior. Use the bundled stores or implement the
capability for atomicity. Upgrade all writers before relying on the guarantee.
Existing journals are left intact. Older incomplete writes cannot be repaired
from the event ID alone.

An observation can support several interpretations. Recording a source,
revising an interpretation, delivering a message and confirming an external
action remain separate operations. This change does not change the reward
policy, choose a response or send a message.

## Verification

Run `python -m pytest tests/test_ingest_atomicity.py tests/test_v152_concurrency.py`.
Set `TEST_DATABASE_URL` to a disposable PostgreSQL database for the second backend.
The late-failure test compares persisted state after restart with a single
successful input at the same time. Other cases cover cancellation after a
dialogue write, simultaneous deliveries, two relationships sharing affect,
a paused model call, and game clock and character binding replays.
