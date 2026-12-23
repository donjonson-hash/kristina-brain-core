# Learning from confirmed outreach

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · A2 · Requires [atomic ingest](ingest-atomicity.md)

A reservation budgets an attempt. Only a host report of a successful transport
operation can open a reply window. The core cannot independently verify the
transport, prove that a person read a message or determine why they responded.

For hypothetical decisions use [isolated previews](isolated-preview.md). The live heartbeat can still update learning and sleep when sending is disabled.

## Host contract

1. Call `heartbeat_tick(scope, commit_proactive_send=True)` for an engine decision
   or `claim_proactive_slot(scope)` for a host decision. Keep the returned
   `reservation_id` with your outbound job. A preview or a blocked attempt has no key.
2. Send through the host's transport. Record the transport's stable message ID
   alongside the reservation in the host's durable outbox.
3. After success submit the same pair of IDs until acknowledged. If the result
   is unknown, reconcile with the transport. Retrying a receipt never requires
   resending the text. On a definite failure or an abandoned draft, cancel.
4. Call `ingest_message` with a stable input event ID. The first subsequent
   input within the reply window can earn credit when adaptive learning is on.

```python
# Called from a durable outbox after the transport returned a message ID.
async def on_sent(engine, scope, reservation_id, message_id):
    return await engine.confirm_proactive_delivery(
        scope, reservation_id=reservation_id, delivery_id=f"tg:{message_id}"
    )

async def on_abandoned(engine, scope, reservation_id):
    return await engine.cancel_proactive_slot(scope, reservation_id=reservation_id)
```

| Operation | HTTP POST | MCP |
| --- | --- | --- |
| Decide and reserve | `/v1/heartbeat/{scope}` with `commit_proactive_send=true` | `brain_decide_proactive` with the same flag |
| Reserve a host decision | `/v1/proactive/claim/{scope}` | Python or HTTP |
| Confirm | `/v1/proactive/confirm/{scope}` with `reservation_id` and `delivery_id` | `brain_confirm_proactive_delivery` |
| Cancel | `/v1/proactive/cancel/{scope}` with `reservation_id` | `brain_cancel_proactive_slot` |

HTTP takes JSON. Include `scope_id` in MCP arguments. Both IDs must be nonempty
strings up to 256 characters without surrounding whitespace or a NUL. The
first transition returns `applied=true`. An identical retry returns
`duplicate=true` and the receipt's original confirmation time. Schedule fields
reflect current state. Conflicts raise `ValueError` in Python, HTTP 422 or MCP
`isError`. A webhook 2xx only acknowledges dispatch to the integration. For a
webhook 502 the header `X-Brain-Reservation-Id` carries the key if one was issued.
Recording a dialogue turn via `record_assistant_reply` cannot confirm transport.

## Identity, timing and migration

- Identities are scoped to the relationship even with shared affect. One
  reservation can bind one receipt. The same transport ID in another
  relationship is independent. If multiple channels share a scope, namespace IDs.
- SQLite and PostgreSQL add `brain_proactive_contacts` without promoting old
  schedule rows. The table stores IDs, scope, timestamps, status and outcome
  without message content. Keep this ledger across restarts. The core does
  not expire receipts. Custom stores need `ProactiveContactStore` to reserve,
  confirm or cancel. Hosts must upgrade all writers together.
- `last_proactive_at`, `recent_intentions` and the daily count track attempted
  outreach. Cancellation preserves cooldown and attempt limits. A newer slot
  supersedes a pending slot. A late confirmation for a superseded or cancelled
  slot fails explicitly. Reconcile uncertain sends before requesting another slot.
- The latest confirmed delivery wins attribution. An open reservation cannot
  replace it. The clock starts when the core accepts the receipt, including
  delayed reports. Earlier inputs are never retrospectively rewarded.
  If an input arrived between the reservation and its receipt, later silence is
  not recorded as `ignored`: that input may have been the answer. Confirm right
  after the transport succeeds to let such an answer earn credit.
  When the window expires, the next heartbeat or late input can record
  `ignored`. Coincident timestamps are ordered by transaction and contact
  identity. A delivery confirmed with learning disabled remains ineligible.
- A confirmation commits the receipt and eligibility pulse together. Reply
  scoring commits with the incoming event. Timeouts use the same relationship
  lock. The ledger records at most one outcome for a receipt, even if two
  workers race. The external network send remains the host's responsibility.
- For an already delivered independent message use
  `record_external_proactive(scope, delivery_id=...)`. Include `reservation_id`
  when reporting a reserved send. During cooldown an active reservation
  requires its key for a new identified delivery. The legacy call without
  either ID consumes the pending slot during cooldown, or records an
  independent delivery. **Unidentified reports cannot be deduplicated.**
  Migrate retrying callers to stable IDs before enabling retries.

## Verification

Run `pytest -q tests/test_proactive_delivery.py tests/test_delivery_api.py`.
Set `TEST_DATABASE_URL` to a disposable PostgreSQL database to add the second
backend. The transport tests use simulated receipts and webhooks.
