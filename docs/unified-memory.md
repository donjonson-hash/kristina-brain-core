# Memory across scenes, outcomes and sleep

Since 1.17, Core gives each observer one retrieval call. The caller can ask which experiences are relevant and whether a specific claim has support. These answers share the same storage revision. The application owns the story, local text, entity resolution and available actions. The core accepts opaque structured identifiers and never reads the host's conversation transcript.

## A control case

A guest sat next to someone in a café. That night the guest dreamt about the same person sitting in a lounge. A ring on a cup in the dream evokes the two cups in the café. A second observer has the same dream and an independent record of the lounge visit.

Run `python examples/memory_replay.py` with the package installed. Both observers receive the same 36 later observations. The example closes and reopens SQLite and checks these results.

| Stored evidence | Together in café | Together in lounge | Touch in lounge |
| --- | --- | --- | --- |
| Café and dream | verified | unknown | unknown |
| Both visits and dream | verified | verified | unknown |
| Another observer | unknown | unknown | unknown |

The example checks the model inputs a host could build. It uses no LLM. Human experience and perception inspire the separation of responsibilities. Buffer sizes and attention limits are engineering choices.

## Information flow

~~~mermaid
flowchart TD
    A["Host classifies input"] --> B{"Source"}
    B -->|"Observed or confirmed"| C{"Time"}
    C -->|"Current"| D["Scene"]
    C -->|"Episode ID"| E["Past encounter"]
    B -->|"Report, hypothesis or dream"| F["Associations"]
    G["Outcome or goal update"] --> H["Experience and active goal"]
    N["Accepted reply"] --> O["Intention"]
    O --> P{"Time and scene ready"}
    D --> P
    D --> I["Memory neurons"]
    E --> I
    F --> I
    H --> I
    P -->|"Yes"| I
    I --> J["Working set"]
    I --> Q["Private attention"]
    D --> K["Probe one context"]
    E --> K
    D --> L["Check action requirements"]
    H --> L
    F --> M["Sleep or full buffer"]
    M -->|"Merge repeats"| F
~~~

| Responsibility | Input | Output |
| --- | --- | --- |
| Perception | One character's observations from the host | Stable IDs for actor, encounter, place and cue. A name can have multiple candidates. |
| Declarative memory | Current scene and separate past episodes | Versioned facts with source, event ID and dialogue revision |
| Association | Reports, hypotheses, dreams and shared cue IDs | Pointers to related experience and source-labelled imagery |
| Experience | Predictions, observed results and the active goal | Pending expectations, learned counts, goal phase and supporting event IDs |
| Prospective memory | Accepted reply and a clock or verified scene condition | A pending intention, its topic and related cues when eligible |
| Attention | Query IDs plus one hop through shared tags or explicit outcome links | A ranked working set of at most seven entries by default |
| Verification | One live scene or a single past episode | Per-slot evidence and one of three statuses |
| Consolidation | The relationship's recent associations | Repeat counts and a bounded archive, without changing the facts |

The selectors share a read-only snapshot. They can be extended independently. Retrieval does not dispatch the five-role subagent bus, run a motor pulse, consume behavioral energy, issue a command or call an LLM. Existing skills, synaptic weights, dialogue history and raw sensory data stay with their own subsystems. This interface exposes the experience behind a plan. Learning a new motor skill is outside this implementation.

## Host contract

Use one persistent `scope_id` per observer, relationship and story. A shared mood via `affect_scope` leaves these memories separate. Only submit events this observer knows about. Use opaque IDs matching `[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}`. Each capture accepts up to 16 optional cue IDs, such as an object, sensory detail, need or topic. Use the same ID when the cue genuinely recurs. There is no automatic translation of dialogue to IDs.

| Python | Authenticated HTTP | Operation |
| --- | --- | --- |
| `observe_scene(scope, event_id=..., source=..., facts=..., cues=..., episode_id=...)` | `POST /v1/scene/{scope_id}` | Record one inbound batch. Omit the episode ID to update the current scene. |
| `record_dream(scope, reply_id=..., facts=..., cues=...)` | `POST /v1/memory/dream/{scope_id}` | Attach imagery to the latest accepted assistant reply. Source is always dream. |
| `remember_intention(scope, reply_id=..., intention_id=..., topic=..., target=..., not_before=...)` | `POST /v1/memory/intention/{scope_id}` | Record a personal plan with activation conditions. |
| `resolve_intention_memory(scope, intention_id=..., event_id=..., outcome=...)` | `POST /v1/memory/resolve/{scope_id}` | Record completion or withdrawal. |
| `recall_memory(scope, cues=..., probe=..., episode_id=..., limit=7, tick=...)` | `POST /v1/memory/recall/{scope_id}` | Query one revision. No write tick. |
| `clear_expectations(scope)` | `DELETE /v1/expectations/{scope_id}` | Clear scene, episodes, associations, intentions, goals and expectations in this relationship. |

Writes require an authenticated host and count as one write tick per HTTP request. HTTP 409 signals an unavailable anchor or a conflicting update. HTTP 422 signals a malformed request. Host-side free text and caches have their own erasure lifecycle.

### Write and correct

Ingest a unique event first. Use `observe_scene` before planning or claiming on that event. One batch contains 1–16 distinct slots. An identical retry with reordered facts or cues is idempotent. A different payload on the same event conflicts. An observation with `episode_id` stores past evidence only. Its HTTP response still describes the live scene. Query the episode to inspect past evidence.

~~~python
scope = "npc:7/story:1/player:4"
place = {"subject": "party", "relation": "place", "value": "cafe"}
visitor = {"subject": "party", "relation": "guest", "value": "guest-7"}

await brain.ingest_message(scope_id=scope, event_id="e10", user_input="Visit confirmed")
await brain.observe_scene(
    scope, event_id="e10", source="confirmed", episode_id="visit-1",
    facts=[place, visitor], cues=["two-cups"],
)
~~~

The host assigns a stable ID to a completed episode when it records it. Changing a live location does not create a historical visit automatically. The host must record that visit separately. Only observed and confirmed batches can write past evidence. A replacement or withdrawal cites the previous event in the same slot of the same episode with `replaces`. Separate IDs for people, episodes and places avoid accidentally reusing a subject. The reserved `alias` relation cannot verify a probe or authorize a goal.

For an unsolicited dream, first call `record_assistant_reply` and check `accepted`. The dream annotation is separate from delivery and creates no artificial user observation.

~~~python
reply = await brain.record_assistant_reply(
    scope_id=scope, reply_id="r20", reply_text="Two cups by the window.", is_proactive=True,
)
if reply["accepted"]:
    await brain.record_dream(
        scope, reply_id="r20", facts=[{**place, "value": "lounge"}, visitor],
        cues=["cup-ring", "two-cups"],
    )
~~~

If the host later summarizes this reply, keep the original source. Reusing generated prose as a confirmed event would defeat the boundary. An incoming dream reported by the user can use the existing `observe_scene(source="dream")` without an episode ID.

### Read and act

~~~python
memory = await brain.recall_memory(scope, cues=["cup-ring"], episode_id="visit-2", probe=[visitor])
assert memory["probe"]["status"] == "unknown"
assert any(row["source"] == "dream" for row in memory["working"])
~~~

Each result has a storage `revision`, a `working` list, `attention` and an optional `probe`. With an episode ID the probe uses that historical record exclusively. Omitting it selects the current scene. The working set may include related records from other times. Each carries its own zone, source, event ID and reason. Treat historical facts and all associations as context only.

- A probe checks 1–8 distinct slots for **one subject**. All matches give `verified`. Any known different value gives `contradicted`. Remaining cases give `unknown`. A missing episode, withdrawn fact or unconfirmed detail stays unknown. Evidence is returned for each known slot even when `limit=1`.
- Pinned evidence ranks first. Direct matches count shared cue, episode, subject or value IDs. The next hop can find the original event for a result, the results supporting a goal, or a shared explicit tag. Links cannot propagate a second time. Relation labels never create links. Eligible intentions and the active goal can initiate a wave independently of the query. Activation, recency and stable IDs break ties within a priority band. A manual query without cues or a claim also allows recent entries. A legacy outcome without a resolution revision uses its source revision for ranking.
- `working` is bounded to 1–16 entries. A probe can inform an agent's choice to ask, remember, allow uncertainty or stay silent. Only the [goal planner](experience-goals.md) can authorize a step, using current [scene evidence](scene-memory.md), supported outcomes and legal methods. An old verified meeting never establishes current presence.

## Autonomous attention

Version 1.18 implements the original signal and receptor design inside the memory read. A neuron is a local computation per trace. Seven types of traces share one immutable snapshot. No thread, remote service, conversation cache or language model is started per neuron. The host drives the clock by calling the engine.

- Direct `recall_memory` uses the network with a neutral neuromodulator field. All existing profiles can call it.
- For automatic attention, set `memory_neurons=True` on a Python `PersonaProfile` or include `"memory_neurons": true` in the character sheet. Existing profiles default to false. Merge the setting into the character's existing sheet when using the replacement API.
- On an accepted input and each heartbeat the enabled character receives a separate `memory` object. Send optional `memory_cues` and `memory_tick` to `ingest_message` or `heartbeat_tick` and their equivalent HTTP bodies. Input tags are stimuli only. Ingest recalls prior knowledge before the observation is published. Use `observe_scene` and then `recall_memory` if the current event changes a fact. Duplicates have no new activation.
- Both calls use the existing emotional and cognitive state to shift thresholds. They read personal memory from the relationship's own scope even if several characters share affect. No extra motor pulse, LLM call, task, command or message is created. Webhook deliveries exclude the new memory field. A heartbeat can return `attention.mode="revisit"` together with `effective_decision.action="none"`.
- The host decides whether to use a recollection and how to express it. No response templates are embedded. Automatic reads do not bring up unrelated recent records. When the working set fills, the tick keeps at least one verified current scene entry if available. Check a specific slot with a probe if it must be present.

### Signal propagation

1. A trace recognizes explicit cues, confirmed probe evidence, a ready intention or the current goal. It compares the input to its zone threshold via `NeuronNode.effective_threshold`. Known claims are checked against the selected scene independently of attention.
2. Firing traces send through shared cue IDs or causal references. Each receiving trace sums distinct currents once and compares the result to its own threshold. The second wave ends there. A name alone with several verified candidates cannot spread either biography. Candidates from current and past records remain visible in `attention.ambiguous` even with a one-entry working set.
3. For each shared cue a single strongest sender contributes. A cue appearing in many records has gain `min(1, sqrt(3 / count))`. An edge starts at `0.68 × gain`. Each additional distinct verified episode pairing a query tag and the shared cue adds `0.08 × gain`, up to three increments. The best-supported query pair is used. These are initial engineering parameters. The strength is recomputed from retained evidence, so retractions and evictions also remove support. Matching images collapse before counting even if sleep has not run. Neither images nor reads provide paired evidence.
4. The working set prioritizes probe evidence, direct matches, ready intentions, current goals, causal links, associated records and finally passive context. `activation` and `threshold` measure salience only. `attention.fired` counts responding traces by zone before truncation and `inhibited` counts subthreshold associations.

| Attention mode | Meaning |
| --- | --- |
| `idle` | No active recollection. An automatic read can still contain the current scene. |
| `verify` | Probe lacks full support or the leading association needs checking. |
| `disambiguate` | A shared alias maps to multiple known identities. |
| `revisit` | The leading trace is a ready personal intention. |
| `remember` | A claim was verified or other relevant experience came to mind. Consult each row's source. |

### An intention can wake up in silence

A writer intends to write about a voice in the morning. An editor still expects a different piece. Store the assignment in verified scene facts and the new idea separately. The example assumes a running BrainEngine named `brain`, an enabled profile, and a timezone-aware datetime `morning` supplied by the application.

~~~python
reply = await brain.record_assistant_reply(
    scope_id=scope, reply_id="r21", reply_text="Tomorrow I want to write about voice."
)
target = {"subject": "draft-2", "relation": "status", "value": "written"}
if reply["accepted"]:
    await brain.remember_intention(
        scope, reply_id="r21", intention_id="write-2", topic="voice",
        target=target, not_before=morning,
    )

# At or after morning, without an incoming message or a cue about writing.
tick = await brain.heartbeat_tick(scope)
memory = tick["memory"]
~~~

The host supplies the structured plan, identifies the accepted reply and owns the calendar. Python `not_before` requires an aware datetime, HTTP expects an ISO 8601 string with a UTC offset. A game can instead set `not_before_tick` and supply an absolute integer tick from 0 to 2⁵³ − 1 with each read. A missing tick leaves game plans dormant. A time of day alone cannot identify a game day. Use one time scale per plan. An optional `requires` list specifies 1–8 confirmed live facts. At least one trigger is required and all specified conditions must hold together. The input topic and up to 16 cues are opaque IDs. A dream annotation and an intention cannot originate from the same reply.

The plan stays pending until resolved. Readiness is reevaluated on every read. Only a later accepted inbound event can withdraw it with `outcome="withdrawn"`. For `outcome="completed"`, first record the matching target triple in the live scene as observed or confirmed on that same newer event. Then pass its ID to `resolve_intention_memory`. A reported success, dream, old observation or executed command cannot certify completion. The wake condition controls recall only. The execution queue's expiry time is independent.

A scope retains up to 32 pending plans and 64 resolution receipts. Retrying an identical retained write returns `applied=false`. A full pending set rejects new plans instead of evicting an open item. A reset fences delayed annotations. The writer replay in `examples/memory_replay.py` compares two histories with identical assignments, phone calls and morning clocks after restart. Only one writer formed a plan. Neither is assumed to have completed a draft.

## Bounds, recovery and rollout

The store keeps up to 128 current slots, 32 live leads and 128 past episodes of up to 16 slots each. The least recently updated past episode expires first. A separate buffer of 32 association records compacts at the next insertion or during `run_sleep_consolidation`. The archive keeps at most 128 distinct records. Identical images merge only within the same source and channel. Repetitions affect the repeat count and last occurrence. Neither sleep nor recall upgrades a source. A confirmed slot clears matching live leads while their source-labelled associations may remain.

All these records share a scope-local revision in the existing SQLite or PostgreSQL expectation row. Older 1.16 scenes and leads are readable. Previously lost metadata cannot be inferred. Reset leaves a numeric watermark that rejects delayed writes. Roll out compatible writers before enabling episode capture. Application adapters still need to emit structured records, consume retrieval results and preserve source when producing summaries. A production conversation needs a separate evaluation after that integration.
