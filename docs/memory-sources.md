# Memory sources and interpretations

An agent can change its mind about a conversation while keeping the original speaker, time and words intact. This opt-in contract adds provenance to [unified memory](unified-memory.md). It works locally and through the authenticated HTTP API.

## What belongs where

The host keeps an immutable original, any fragment boundaries and the delivery receipt. Its lookup key is the authenticated tenant, relationship scope and `source_id`. Use a separate scope for each observer, partner and story. Never reuse an ID for different text. When an original expires, treat its exact wording as unavailable. Do not reconstruct a quote from an interpretation.

Brain Core stores a versioned **reference** to that event. It does not fetch messages, validate external receipts or copy the original text into the source journal. The host assigns the author and classifies the evidence. All IDs in the record are opaque, match `[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}` and must not contain personal data. The server binds the first observer to the scope until reset.

| Channel | Requirements | Allowed meanings |
| --- | --- | --- |
| `observation` | An ingested event, external author and no receipt | `observed` and `confirmed` can support scene facts. A `reported` claim, `hypothesis`, `dream`, `fiction`, `uncertain` or `synthetic` input can only supply a lead. |
| `reply` | An accepted reply, the observer as author and a distinct `delivery_id` from the host | A `statement` can carry an intention. A `dream` can supply imagery. `fiction`, `hypothesis` and `uncertain` are available for interpretation. |

## Write order

1. Record the dialogue event with `ingest_message` or `record_assistant_reply`. For a reply, wait for actual transport confirmation before registering a source. Serialize a relationship's turns so the next input cannot invalidate a pending reply.
2. Use `record_memory_source` on the current incoming event or accepted reply. The response supplies the dialogue `revision` and `schema_version` 1. An offset is required for `occurred_at` and the stored time is UTC.
3. Project structured evidence with `observe_scene`, `record_dream` or `remember_intention` as appropriate. These existing calls now attach the matching source ID. Register later evidence before resolving a plan. Completion requires the matching fact from a later live observation. A reported cancellation may withdraw a plan. Speculative evidence cannot resolve it.
4. At any later time use `interpret_memory` to append a reading or a correction. A reading alone neither verifies a fact nor schedules work. Use the existing scene correction mechanism for changes to facts.

Each call commits independently. An identical retry returns `applied: false`. Changing an existing source, reusing a receipt, attempting to label an already projected turn or presenting a stale version raises `ExpectationConflict`. Re-read on conflict. Existing unregistered turns retain the previous behavior.

## API example

Use the existing authorization headers and the same scope on each route. These are the JSON bodies for the Python models after the host has recorded and delivered reply `r15`.

`POST /v1/memory/source/{scope_id}` · `record_memory_source(scope_id, source=MemorySource(...))`

```json
{
  "source_id": "line15", "observer_id": "writer", "author_id": "writer",
  "channel": "reply", "event_id": "r15", "kind": "statement",
  "occurred_at": "2026-01-02T01:30:00+05:30", "delivery_id": "delivery15"
}
```

`POST /v1/memory/interpret/{scope_id}` · `interpret_memory(scope_id, interpretation=MemoryInterpretation(...))`

Use the actual source revision from the previous response. This example assumes revision 15.

```json
{
  "source_id": "line15", "source_revision": 15, "interpretation_id": "view1",
  "zone": "episodic", "meaning_id": "reading-together", "expected_version": 0
}
```

Each zone has its own versions starting at 1. Use zero as the initial expected version. A subsequent reading needs a new interpretation ID and the current version in that zone. Optionally cite a later source in the same scope via `basis_source_id`. Explicit `meaning_id: null` withdraws the reading and preserves prior versions. `sequence` orders readings across all zones for one source.

Available zones are `working`, `episodic`, `semantic`, `autobiographical`, `emotional`, `associative`, `prospective`, `procedural` and `creative`. The host can choose them explicitly or enable [automatic routing](autonomous-memory.md) from 1.21.

`POST /v1/memory/lookup/{scope_id}` · `memory_source(scope_id, source_id="line15")`

```json
{"source_id": "line15"}
```

Lookup returns `source`, ordered `interpretations` and linked `intentions` retained by prospective memory (pending and the last 64 resolved plans per scope). A missing source returns null and two empty lists. HTTP uses 409 for conflicts and 422 for invalid requests. Lookup is a read for tenant quotas.

## Revisions of creative work

For delivered statements linked to explicit authoring events, see [work revisions](work-revisions.md). This experimental Python API keeps a work's first statement and the predecessor of each edit separate from changes to the interpretation of a source.

## Storage and reset

Startup adds `brain_memory_sources` and `brain_memory_interpretations` in SQLite and PostgreSQL. Each append and the corresponding memory revision commit together. Only two channel heads and the observer ID need to travel with the active state. The journal has no 20-message limit. Upgrade all writers before using the new operations. Custom stores must implement `get_memory_entry` and the optional transactional append and reset arguments to `commit_expectation_state`.

`clear_expectations` (HTTP `DELETE /v1/expectations/{scope_id}`) erases this scope's journal and projections together. A revision watermark blocks re-registration of the previous turn. The host manages deletion of its own originals and receipts separately.

## Replay

Run `python examples/memory_sources.py` from the repository root with the package installed. One promise has episodic and emotional readings, plus a timed intention. After 28 intervening inputs, sleep and a SQLite restart, three independent relationships produce a pending plan, a withdrawal and a verified completion. The example uses a simulated host journal and receipts. It makes no network calls.
