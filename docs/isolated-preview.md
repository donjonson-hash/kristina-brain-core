# Comparing outreach decisions without a live tick

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · A4

Use `preview_proactive` to ask whether the current outreach policy would
initiate contact. A result of `message` is a hypothetical decision. It has
no reservation or delivery ID and gives the host no authority to send.

```python
report = await brain.preview_proactive("pair", variants=[
    {"name": "now"},
    {"name": "later", "hours_ahead": 12},
    {"name": "draft", "proactive_threshold": 0.9, "enable_slow_modes_in_decisions": True},
])
for item in report["variants"]:
    print(item["name"], item["at"], item["effective_decision"])
```

Run [the offline example](../examples/isolated_preview.py) with
`python examples/isolated_preview.py` after installing the package.
It uses a temporary database and a fixed UTC clock.

## Inputs and results

- HTTP uses the normal API key and `POST /v1/preview/{scope_id}`. Example body
  `{"variants":[{"name":"now"},{"name":"later","hours_ahead":12}]}`.
  Tenant requests count as reads. The dashboard preview compares current and
  draft threshold and slow-mode settings. Unsaved cooldown changes are excluded.
- MCP exposes `brain_preview_proactive` with the same fields and a `scope_id`.
  Python alone accepts an additional `affect_scope` for shared affect.
  No interface accepts a commit flag, character binding or arbitrary state patch.
- An empty request object compares one variant named `current`. An explicit list
  must have 1–16 unique printable names, 1–64 characters each without outer
  whitespace. Each entry accepts an elapsed duration of 0–168 hours, an optional
  threshold in (0, 1] and an optional boolean slow-mode switch. Other policy
  settings come from the resolved profile.
- The optional request-level `game_hour` in [0, 24) anchors game time at
  `as_of` for this request only. Each projected time advances from that same
  anchor according to the configured game day. Wall clocks use scene and
  profile settings.
- Results preserve request order. Compare `effective_decision` after the
  applicable brakes. The baseline and shadow decisions show the two underlying
  policies. Multiple brakes can apply, so `silence_reason` and the policy's
  `reason` may differ.

## Boundaries

The store pins one consistent read view for the relationship, shared affect,
character, schedules, dialogue, world and enabled decision inputs. SQLite uses
a query-only transaction. PostgreSQL uses read-only repeatable read. A custom
store must implement the optional `SnapshotStore.read_snapshot()` contract or
preview fails before reading. The transaction ends before projecting variants.

Each variant evaluates one period without intervening events. The engine
projects emotional drift, mode relaxation, clocks and time windows while
keeping learned weights and recorded evidence fixed. It never runs the LLM,
writes telemetry or memory, applies feedback, consolidates sleep, consumes a
slot, contacts the webhook or changes the live engine clock. A different
variant cannot inherit its state. This does not predict the other person's
reply or simulate a sequence of future interactions.

A real `heartbeat_tick(..., commit_proactive_send=False)` still advances state
and can process timeouts and sleep. It cannot dispatch the HTTP webhook.
A live decision may differ from a preview after learning or a concurrent update.
Re-evaluate on the live path for delivery. The HTTP webhook requires an explicit
true commit flag, a message decision and a successful reservation. Hosts must
avoid duplicate transport and follow the [receipt contract](proactive-delivery.md).
