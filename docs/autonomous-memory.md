# Autonomous attention and routing

Enable `memory_routing=True` in a character profile to let Brain Core choose memory zones for each newly [registered source](memory-sources.md). This also turns on the existing [attention network](unified-memory.md#autonomous-attention) during ingest and heartbeat. Both flags default to false. Using only `memory_neurons=True` keeps the earlier read-only attention behavior.

## Host integration

```python
from dataclasses import replace
from datetime import UTC, datetime

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, MemorySource

profile = replace(DEFAULT_PROFILE, memory_routing=True)
brain = BrainEngine(AsyncSQLiteStateStore("story.db"), profile=profile)
await brain.start()
try:
    scope = "writer:1/reader:1"
    turn = await brain.ingest_message(
        scope_id=scope, event_id="e1", user_input="First warm the cup, then pour tea.",
        memory_cues=["tea"],
    )
    # The host has stored the original under (scope, "line1").
    await brain.record_memory_source(scope, source=MemorySource(
        source_id="line1", channel="observation", event_id="e1",
        author_id="reader", observer_id="writer", kind="reported",
        occurred_at=datetime.now(UTC),
    ))
    view = await brain.recall_memory(scope, cues=["tea"])
    print(view["working"][0]["origin"], view["working"][0]["zones"])
finally:
    await brain.shutdown()
```

The HTTP API accepts `"memory_routing": true` on the character sheet. The existing ingest and reply requests both accept up to 16 opaque `memory_cues`. Use the same relationship scope for all operations. When several relationships share affect, bind the routing profile to each relationship or its tenant default so that replies and direct recall see the same policy.

1. Ingest recalls prior sources before publishing the new observation. On either channel the enabled engine stages compact signals under the accepted dialogue revision. A draft or a failed delivery creates no source.
2. The host registers the current event, author and evidence kind. Only a delivered outgoing turn with a distinct receipt can become a reply source. Registration writes the source, its first readings and its cue index atomically. Retrying the same registration does not classify it again.
3. The host can add a scene, a dream or a timed/conditional intention as before. A structured intention adds a prospective reading if that zone has never been assigned. A withdrawn reading stays withdrawn.
4. Read `memory_source` to inspect the complete version history. Each automatic interpretation includes `router_version`, a zone, a short reason in `meaning_id` and the source revision. Use `interpret_memory` with the latest zone version for corrections. The `auto.v1.` ID prefix belongs to the router. Setting the associative meaning to null suppresses retrieval through that source's route. Explicit scene evidence and eligible plans remain independently available.

## How the router chooses

These nine zones classify the same source. A routed source competes for one attention slot alongside the existing specialized traces. A ready plan or matching scene keeps its own neuron type. A journal match on its own uses the association neuron and cannot serve as proof.

| Zone | Signal | Boundary |
| --- | --- | --- |
| Working | Every registered turn while enabled | A processing record does not pin the turn in the prompt. |
| Episodic | Opening exchange, cues, observation, own statement or appraisal | A record of an encounter does not confirm the contents of a story. |
| Semantic | Observation or confirmation from the host | Only structured scene evidence answers a fact probe. |
| Autobiographical | Delivered statement by the observer | The observer can remember having said it. |
| Emotional | Non-neutral appraisal or a self-reported feeling in the agent's own statement | The signal describes a reaction at the time. |
| Associative | Opaque cues or a recognized topic | A name match does not establish identity. |
| Prospective | Tentative future language in a delivered statement or an explicit intention | Only a structured intention can become ready, subject to its clock and conditions. |
| Procedural | A sequence of steps from an observed or confirmed event | A reported instruction cannot establish a learned procedure. |
| Creative | A dream or fiction | No change to the live scene. |

Synthetic input receives only a working reading. The deterministic recognizers inspect at most the first 4,096 characters for a small set of Russian and English patterns. They can miss or misclassify phrasing. They do not translate, identify people or verify host assertions. No new model call is made. An existing appraisal can contribute its reaction. The router stores no original words, extracted free text or token hashes.

## Recall and retention

An incoming question about the first words of either speaker can retrieve their opening source by role, even after a restart. The opening identifies the first accepted turn on each channel when routing is enabled from the start. Multiple consecutive messages from one speaker do not consume the other speaker's opening. Missing originals remain unavailable. For dreams, emotions, possible plans and procedures, simple questions can supply topic cues. Other subjects use opaque host cues. The working item carries `origin` and active `zones`. Resolve its exact wording using the authenticated relationship and source ID in the host journal.

The SQLite and PostgreSQL stores add an indexed `brain_memory_cues` table at startup. Lookup selects at most twice the requested working limit of candidates and reads the latest version per zone. It checks the memory revision after joining evidence. Sleep leaves the journal intact. `clear_expectations` removes the scope's sources, interpretations, cue index and any staged routing signals together. Old dialogue messages are not backfilled. Disabling the flag stops staging new signals and automatic use of the index. A turn staged while enabled retains its decision until replaced or cleared.

Run `python examples/autonomous_memory.py` to check both speakers' first words after 32 additional inputs, sleep and restart, then compare a fictional lemon and a timed promise. The example uses a synthetic host journal without a messaging service.

## Coordinated recall

> **Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.**

Enable `memory_coordinator=True` alongside `memory_routing=True` in the profile for a private, bounded trace on ingest, explicit recall and heartbeat. The coordinator defaults to off. Enabling only the coordinator reads structured memory without enabling registration or the source index. Old turns are never reinserted as new events.

Three selectors share one revision. Short-term memory reads current scene evidence. Long-term memory reads past episodes, images, due intentions and indexed associations. Experience reads active goals, pending expectations and the latest retained observation of each outcome per key. The last two observations of opposite sign describe whether a prediction came true. They do not express emotional valence. A quiet tick without cues, a ready intention or an active goal reads only the current scene.

The optional `coordination` member of the memory packet provides the following diagnostics.

- `agents` counts candidate and selected projections. `selected_sources` lists distinct source identifiers in attention order. Different projections of one source can carry separate facts.
- `index` contains up to 32 matched identifiers in search order, hit counts and one-based working ranks if selected. One extra entry detects overflow. The default working limit remains seven. `outside_working` counts activated projections outside that limit. No match does not distinguish an unindexed original from a query with no matching labels.
- `status` is `no_match`, `complete` or `partial`. Completeness applies only to this bounded search. Check `reasons` for index overflow, missing sources, unreviewed evidence or a retained counterexample lost at selection. The existing revision check retries up to eight times and raises ExpectationConflict on exhaustion.
- `reflection` chooses a private task before the ordinary outreach evaluation. It can compare a pair of opposing directly retrieved outcomes, revisit one eligible intention bound to the observer's own delivered statement, defer for ambiguity or incomplete evidence, or select nothing. `grounds` identifies the events. An intention still requires the host's local date and original-message checks. No task is executed or marked complete by recall.

This does not change the external outreach policy, preview, reservations, disclosure permission or weights. Ingest still performs initial appraisal before recall. The host resolves original words separately. Keep trace identifiers inside the authorized relationship and out of generated text.

Run `python -m pytest -q tests/test_memory_coordinator.py tests/test_experience_recall.py` for restart, quiet hours, paired snapshots, visibility of opposing observations, isolation and revision races.

For an optional comparison before reserving a spontaneous contact, see [Memory reappraisal](memory-reappraisal.md).
