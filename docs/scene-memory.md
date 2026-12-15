# Scene memory for game NPCs

Two travellers share a name. A witness saw one arrive. Another NPC heard a rumour. Both can remember the name tomorrow, but only the witness has evidence for an action addressed to the visitor.

Use one relationship scope per observer, story and player. Keep display names, dialogue and the mapping to stable entity IDs on the game server. Ingest only the observations available to that NPC. Shared mood through `affect_scope` does not share this memory.

In 1.17+, [unified memory](unified-memory.md) adds optional retrieval cues, independent historical episodes and dream annotations. This page describes live scene updates with `episode_id` omitted.

## Record the evidence

With Core 1.16.0+ the Python methods below also have authenticated HTTP routes. In the SDK 0.10.0+, replace `ingest_message` with `ingest` and use the same two scene methods.

| Operation | Route | Result |
| --- | --- | --- |
| `observe_scene(scope, event_id=..., source=..., facts=...)` | `POST /v1/scene/{scope_id}` | Current view plus `applied`. One tenant write tick per request. |
| `scene_memory(scope)` | `GET /v1/scene/{scope_id}` | Current `facts`, `aliases` and unverified `leads`. |
| `clear_expectations(scope)` | `DELETE /v1/expectations/{scope_id}` | Clears the scene together with expectations and goals in this scope. |

```python
scope = "npc:innkeeper:p:7"
place = {"subject": "visit-7", "relation": "place", "value": "inn-4"}
visitor = {"subject": "visit-7", "relation": "visitor", "value": "guest-29"}

await brain.ingest_message(scope_id=scope, event_id="book", user_input="Register checked")
view = await brain.observe_scene(scope, event_id="book", source="observed", facts=[
    place,
    {"subject": "guest-17", "relation": "alias", "value": "name-3"},
    {"subject": "guest-29", "relation": "alias", "value": "name-3"},
])
assert view["aliases"]["name-3"] == ["guest-17", "guest-29"]

await brain.ingest_message(scope_id=scope, event_id="badge", user_input="Visitor verified")
await brain.observe_scene(scope, event_id="badge", source="confirmed", facts=[visitor])
```

The host classifies the source. Only `observed` and `confirmed` write current facts. Use `reported` for second-hand information, `hypothesis` for a possible explanation and `dream` for imagined events. These go to `leads` and never update a fact, name index or learned outcome. Confirming a slot removes its earlier leads. None of the scene calls changes the outcome counters.

A slot is one `(subject, relation)` pair with one current value. Use different subjects for different encounters. Represent an event with several slots, e.g. `greeting-1/actor`, `greeting-1/recipient` and `greeting-1/place`. The reserved relation `alias` groups stable IDs by a host-defined name key. Even a single known candidate cannot identify a new visitor. Confirm that link separately on the encounter. The engine has no access to an omniscient roster or a text classifier.

Every fact and lead includes its `source`, inbound `event_id` and `revision`. A change to a current value requires `replaces` with the current fact's event ID. A new confirmation of the same value refreshes its event ID. A stale replacement fails the whole batch. To withdraw a fact, send `value=None` (JSON null) with `replaces`. Retraction leaves the slot unknown.

```python
await brain.ingest_message(scope_id=scope, event_id="corrected", user_input="Badge corrected")
await brain.observe_scene(scope, event_id="corrected", source="confirmed", facts=[
    {**visitor, "value": "guest-17", "replaces": "badge"},
])
```

## Check before acting

On an action in a [goal opportunity](experience-goals.md), supply `requires` with 1–8 distinct slots and their expected values. Omit it for unrestricted methods. For example, the following option is available only while the original visit and guest match. The correction above blocks it.

```python
action = {"name": "hand-over-map", "cost": 1, "limit": 1, "requires": [place, visitor]}
```

Each requirement must match a current fact exactly. An alias cannot be a requirement. The planner still needs positive evidence from prior outcomes and sufficient benefit. It can choose another eligible method, wait or pause an ongoing goal. A plan carries `requires` and `scene_evidence` for its next step, separate from the learned outcome IDs in `evidence`. Read the decision status before using any of these fields. A saved plan is historical until rechecked.

Use the same action definitions on every check. The core evaluates the current facts again inside `claim_goal`. Changing or removing the selected conditions revises the goal and requires a fresh claim. If the evidence is missing, the original goal can resume after confirmation, subject to its deadline. The host validates current world permissions, executes only a newly issued top-level command and records the result. An action can finish before a later correction arrives.

## Ordering, bounds and reset

- Ingest a fresh, unique event first. Send at most one batch of 1–16 distinct slots with one source per event, before planning or claiming on it. An identical retry while that input is current returns `applied=false`. Send different sources as separate events.
- IDs use `[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}`. Free-form text belongs outside the scene API. HTTP 422 means malformed input. HTTP 409 indicates stale, inconsistent or over-capacity evidence.
- Each scope holds up to 128 current facts and the latest 32 unresolved leads. Retract obsolete facts to free space. Confirmed facts survive unrelated input and restarts. The host reports departures, ownership changes and other world transitions explicitly.
- SQLite and PostgreSQL use the existing expectation row. Scene writes and decisions compare both the dialogue and memory revisions. A reset keeps a numeric revision so a delayed retry cannot revive a cleared scene. Ingest a new event after erasure. Roll out 1.16.0+ on every writer before enabling this feature.

## Local time on arrival

In Core 1.19, set `scene_clock=True` on a wall-clock character to follow the current location in each relationship. The host resolves a verified shared location to an IANA region. A single observation stores the location and zone together. The example assumes a new relationship with an empty scene.

```python
await brain.ingest_message(scope_id=scope, event_id="arrival", user_input="We arrived.")
await brain.observe_scene(
    scope, event_id="arrival", source="confirmed", agent_timezone="Africa/Casablanca",
    facts=[{"subject": "pair", "relation": "place", "value": "destination-1"}],
)
profile = await brain.profile_for(scope)
assert profile.timezone == "Africa/Casablanca"
```

The same optional `agent_timezone` field is available on the HTTP scene route. Use it only with a current, nonempty `pair/place` fact from an `observed` or `confirmed` event. The zone is visible to that relationship's host. The display name of the place stays with the host.

To move or correct the zone, cite the current place event with `replaces`. Replacing the place without a zone, retracting it, or clearing the scene restores the profile's zone. A dream, a historical episode, a report or a hypothesis cannot change these hours. Other relationships, the counterparty clock and game time stay independent.

The initial ingest precedes scene confirmation. After a move, read `GET /v1/state/{scope_id}` to render the reply with the new time. The wall clock appears in `fast_state.local_now`, while `updated_at` records the last emotional update. No extra ingest or heartbeat is needed.
