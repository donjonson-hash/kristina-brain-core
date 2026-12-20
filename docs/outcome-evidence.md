# Which observations may change a belief?

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · A3

A visitor says “I will come.” That report can open a question. A subsequent
dream, prediction or second report cannot settle it. A check-in record can.
No-show evidence requires a completed attendance check. Silence alone is
insufficient.

## Journaled relationships

Ingest one event, register its source and then write any projection,
expectation or goal transition before moving to the next input. When memory
routing is enabled the first incoming observation already requires a source.
Once either channel of the relationship has a source, a missing observation
cannot fall back to the pre-journal API. Clearing retains this requirement.

| Incoming kind | Open or withdraw | Score either sign | Change goal, claim, receipt or effect |
| --- | --- | --- | --- |
| `observed`, `confirmed` | Yes | Yes | Yes |
| `reported` | Yes | No | No |
| `dream`, `fiction`, `hypothesis`, `synthetic`, `uncertain` | No | No | No |
| Missing, mismatched or stale | No | No | No |

`unknown` leaves an expectation open and writes nothing. An invalid transition
raises `ExpectationConflict` or HTTP 409. Rejection consumes neither the question
nor the next opportunity to supply a real observation. Replaying a retained
identical resolution returns `applied=False`. A goal check with no evidence
and no prior goal can return a passive wait without writing any transition.

```python
from datetime import UTC, datetime
from kristina_brain import MemorySource

scope = "guide:guest-7"

async def observe(engine, event, text, author, kind, when):
    await engine.ingest_message(scope_id=scope, event_id=event, user_input=text)
    await engine.record_memory_source(scope, source=MemorySource(
        source_id=f"log.{event}", event_id=event, channel="observation",
        observer_id="guide", author_id=author, kind=kind, occurred_at=when,
    ))

await observe(engine, "invite", "I will come.", "guest", "reported",
              datetime(2026, 12, 18, 9, tzinfo=UTC))
await engine.open_expectation(scope, expectation_id="visit", key="arrives", source_event_id="invite")
await observe(engine, "scan", "Checked in.", "frontdesk", "confirmed",
              datetime(2026, 12, 19, 9, tzinfo=UTC))
answer = await engine.resolve_expectation(
    scope, expectation_id="visit", outcome_event_id="scan", outcome="occurred",
)
assert answer["history"][-1]["outcome_origin"]["source_id"] == "log.scan"
```

HTTP clients use `POST /v1/memory/source/{scope_id}` with the same fields.
The application is responsible for accurate origin labels and for deciding
whether the observation addresses the stated predicate. The core checks
relationship, channel, event ID, incoming revision, order and allowed kind.
It cannot independently authenticate an external observation.

## Concurrency and reset

Each attempt reads the registered observation head and the expectation snapshot
together. A conditional write checks both snapshot and dialogue revisions on
SQLite and PostgreSQL. A concurrent registration, newer turn or reset forces a
fresh check. An assistant turn advances the dialogue revision only. Equal
timestamps and identical text do not identify an event.

The expectation stores `source_origin` and the closed record adds
`outcome_origin`. Each includes a kind and, when registered, a source ID.
The goal journal stores the origin of its own transition. Goal evidence still
cites outcome event IDs. The IDs of events and sources can differ.

`clear_expectations` erases that relationship's memory data and keeps a numeric
boundary plus the source requirement. The existing dialogue and A1 deduplication
receipts survive. An old input, duplicate or later assistant reply cannot reopen
an expectation. Use a genuinely new incoming event after a reset.

## Existing installations

- A host without routing or a source journal can still attest to outcomes
  directly. These records carry `kind=host`. The host is the trust boundary in
  this mode. Supply the source first for independent validation of the kind.
  A typed scene on the same input takes precedence over the legacy fallback.
  After a legacy event is used, a late scene or journal entry cannot reclassify it.
- Old cumulative counts in relationships with a source journal or scene
  may include unsupported results. Only 64 closed records are retained.
  A3 preserves the data and signals `review_required=true` on explicit reads.
  Automatic recall excludes that experience. New scoring, planning and reuse of
  those counts are blocked. Old pending items without origin in a journaled
  relationship cannot be scored either. Preserve the original archive and
  replay verified inputs into a fresh scope before switching the application.
  There is no automatic deletion or retrospective change of probability.
- Upgrade all writers for a relationship together. Keep simulation runs in
  separate scopes. These checks govern delayed outcomes and goals. They do
  not isolate the entire runtime from a simulated ingest.

## Integration check

Run `pytest -q tests/test_outcome_origins.py tests/test_evidence_reset.py tests/test_cloud_expectations.py`.
Set `TEST_DATABASE_URL` to a disposable PostgreSQL database for the second backend.

The research snapshot [#74 at 5b9c216](https://github.com/donjonson-hash/kristina-brain-core/tree/5b9c216d272c2158d4b62a557bd5a6ea7373e789)
contains a routed train-arrival test without source records. In a combined
checkout only, apply [the fixture update](integration/74-observation-sources.patch)
with `git apply docs/integration/74-observation-sources.patch`. It registers the
visitor's report and the station's confirmation while preserving all assertions.
