# kristina-brain-core

> Уникальность личности зарождается, когда собственное прошлое впервые становится причиной самостоятельно выбранного будущего.
>
> Общество — когда в будущем одной личности появляется место для будущего другой.

**[Философия Brain Core](philosophy/VISION.md)** · [Манифест](philosophy/MANIFESTO.md) · [Проект Конституции](philosophy/CONSTITUTION.md) · [Эксперименты](philosophy/EXPERIMENTS.md) · [Сооснователям](philosophy/COFOUNDERS.md)

**Dual-timescale affective state, cognitive appraisal, proactive silence policy, and PII-free shadow telemetry engine for autonomous AI agents.**

Most AI agent frameworks solve *what an agent remembers* (passive RAG / context graphs). `kristina-brain-core` solves **when, why, and whether an autonomous agent should reach out or stay silent**:

- **Cognitive Appraisal Pre-Filter (`CognitiveAppraiser`)**: classifies incoming stimuli into normalized reactions (`warmth`, `curiosity`, `concern`, `frustration`, `neutral`) with `<think>` stripping and synonym normalization before mutating agent state.
- **Dual-Timescale State Physics (`AsyncEmotionalCore` + `AsyncOrganismModes`)**: combines 7 fast affective axes (Big Five baseline + circadian quiet hours) with **12 slow exponentially decaying organism modes** (`half_life_hours` from 18h to 336h) featuring a calibrated **conflict brake** and **rapport-gated outreach**.
- **Non-Blocking Multi-Tenant Persistence (`AsyncSQLiteStateStore`)**: serialized WAL-mode SQLite engine with cryptographic SHA-256 event idempotency and persistent outreach cooldowns that survive container/systemd restarts.
- **Hybrid Cloud → Local LLM Cascade (`FailoverLLMProvider` + `OllamaChatProvider`)**: native Ollama `/api/chat` (`think=False`, `format="json"`) and OpenAI-compatible HTTPX pool with automatic circuit breaker (instant permanent trip on `HTTP 401/403/404/410`, timed cooldown on `429/5xx`).
- **PII-Free Shadow A/B Telemetry (`AsyncShadowTelemetryStore`)**: compares baseline vs. 12-mode counterfactual decisions on live traffic without storing message text.
- **World State Anchors & Dual-Clock Quiet Hours (`WorldStateAnchor` + `DualClockGate`)**: single-pass extraction of counterparty location, IANA timezone, and sensory environment cues, preventing cross-timezone night wake-ups (`counterparty_quiet_hours`).
- **Physiological Response Pacing (`ResponsePacingEngine`)**: deterministic typing/reply delay (`delay_seconds`), verbosity hints, and sensory curiosity flags.
- **Built-in MCP Server (`brain-core-mcp`)**: zero-overhead JSON-RPC 2.0 stdio server for Hermes Agent, Claude Desktop, Cursor, and custom runtimes.

## Live Model & B2B Pilot Benchmarks (v1.1.0)

| Provider / Contour | JSON Validity | Appraisal Accuracy | Avg Latency | Role in Cascade |
| :--- | :---: | :---: | :---: | :--- |
| `glm-5.3-flash:cloud` (Ollama Cloud) | 5 / 5 | 5 / 5 | ~1.49 s | Fast primary classifier |
| `qwen3:8b` (Local GPU, `think=False`) | 5 / 5 | 5 / 5 | ~3.76 s | Private local fallback |
| `llama3.1:8b` (Local GPU) | 5 / 5 | 4 / 5 | ~3.34 s | Lightweight local option |

In a 14-day multi-tenant B2B Customer Success simulation across 3 polar accounts, the 12 slow modes corrected **75% of autonomous outreach decisions** — blocking unwanted check-ins to an angry churning account (`wants_space=0.859`) while nudging a warm Enterprise SSO lead (`intent=ask`) and keeping cold leads quiet.

## Installation

```bash
# From a checkout of this version, with Python 3.11+
python -m pip install ".[cloud]"
```

## Quick start

```python
import asyncio
from kristina_brain import (
    AsyncSQLiteStateStore,
    BrainEngine,
    FailoverLLMProvider,
    load_vertical_pack,
    OllamaChatProvider,
)

async def main() -> None:
    store = AsyncSQLiteStateStore("agent_state.db")
    llm = FailoverLLMProvider([
        OllamaChatProvider(model="glm-5.3-flash:cloud", think=False),
        OllamaChatProvider(model="qwen3:8b", think=False),
    ])
    # The core has no built-in persona: bring your own PersonaProfile or start from a pack.
    engine = BrainEngine(store, llm=llm, profile=load_vertical_pack("b2b_csm"))
    await engine.start()
    try:
        res = await engine.ingest_message(
            scope_id="tenant:acme",
            event_id="msg-101",
            user_input="Great onboarding session — how do we enable Enterprise SSO?",
        )
        print(res["appraisal"], res["fast_state"]["for_llm"])

        tick = await engine.heartbeat_tick("tenant:acme", commit_proactive_send=False)
        print(tick["effective_decision"], tick["shadow_comparison"])
    finally:
        await engine.shutdown()

asyncio.run(main())
```

See [incoming appraisal and retry behavior](docs/appraisal-parity.md) for the difference between an omitted reaction and an explicit neutral reaction in Python, HTTP and MCP.

## Proactive delivery

Compare possible decisions with [read-only previews](docs/isolated-preview.md). A heartbeat without a reservation still advances state.

A successful claim or `heartbeat_tick(..., commit_proactive_send=True)` reserves a slot. Report the transport receipt with `confirm_proactive_delivery` to start reply learning. See the [delivery and retry contract](docs/proactive-delivery.md) for Python, HTTP and MCP.

## Learning from delayed outcomes (1.14.0+)

A relationship can retain an open question across unrelated events and restarts. The host names an observable predicate and reports what happened. The core keeps evidence in the relationship's `scope_id`, even when several relationships share an `affect_scope`.

For journaled relationships, [register the current observation and check its origin](docs/outcome-evidence.md) before each transition. A report can open an expectation. Scoring requires an observed or confirmed outcome. The example below uses the legacy host-only interface.

```python
scope = "npc:guide:p:7"
await engine.ingest_message(scope_id=scope, event_id="request-1", user_input="Reserve a place.")
await engine.open_expectation(
    scope, expectation_id="trip-1", key="partner_checks_in", source_event_id="request-1"
)
# Other observations can arrive before a complete attendance record is available.
await engine.ingest_message(scope_id=scope, event_id="roster-1", user_input="Checked in.")
result = await engine.resolve_expectation(
    scope, expectation_id="trip-1", outcome_event_id="roster-1", outcome="occurred"
)
probability = result["beliefs"]["partner_checks_in"]["probability"]  # 2/3
```

| Core method | Authenticated endpoint | Effect |
| --- | --- | --- |
| `open_expectation` | `POST /v1/expectations/open/{scope_id}` | Stores the forecast made before the outcome |
| `resolve_expectation` | `POST /v1/expectations/resolve/{scope_id}` | Records one later observation against that expectation |
| `expectations` | `GET /v1/expectations/{scope_id}` | Returns pending records, beliefs and recent history |
| `clear_expectations` | `DELETE /v1/expectations/{scope_id}` | Clears these collections, derived goals and scene memory for this relationship |

`clear_expectations` is a reset, not deletion of personal data. For a person's request to delete their data, call `await engine.erase_scope(scope_id)` or `DELETE /v1/scope/{scope_id}`. Both remove every core row and cache of that exact scope and report state left in a shared `affect_scope`. The HTTP route also removes the scope from the tenant registry. It works after the daily quota is spent, and a repeat is safe. Treat only a 200 response as done. Neither covers player forecasts (`POST /v1/forecast/forget/{name}`), backups or data held by the host. MCP deliberately has no such tool: an agent must not erase people.

Each write counts as one tenant tick. Use the Python keyword arguments as JSON fields. Use unique opaque IDs matching `[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}` for each expectation, event and optional reply. Use the same format for the stable predicate key.

- The source and outcome must each be the latest successful inbound event when the corresponding update is first applied. The outcome must be newer and distinct. Process events in order within a scope. An optional `delivered_reply_id` links an action taken after the source event. Send it only after the host confirms delivery. The server checks that the reply was accepted on this turn. A concurrent turn can invalidate a prepared reply with `accepted=False` and `reason="stale_dialogue"`.
- Use `occurred` or `did_not_occur` only with observed evidence. `unknown` leaves the expectation open and `withdrawn` closes it without teaching the model. The application interprets the evidence. No text classifier, timer, judge score or reward is involved.
- A Beta(1,1) prior gives `(positive + 1) / (positive + negative + 2)`. At opening, optional `prediction` in [0, 1] overrides the forecast for this episode only. Signed prediction error is the binary observation minus the stored forecast. Estimates have no time decay.
- A scope holds up to 32 open expectations, one per key, and 128 keys across open expectations and learned counts. The last 64 closed records retain identifiers and numeric evidence only. Counts survive history eviction. A replay of a retained identical operation has `applied=False`. Conflicting, stale or out-of-order evidence returns 409. Invalid input returns 422.
- SQLite and PostgreSQL create `brain_expectation_states` during initialization. Each update checks the dialogue and expectation revisions together. Clearing preserves the revision to prevent a delayed write from restoring old evidence. Custom stores need `commit_dialogue_state`, `get_expectation_state` and `commit_expectation_state` for this feature.

## Goals from experience (1.15.0+)

The host describes the current situation, costs and allowed actions. The core uses confirmed outcomes to decide whether to act, which metric to improve and how far to go before the deadline. It can wait, revise a goal or stop when someone else has already achieved it.

Use `consider_goals` for simulation without execution. A separate `claim_goal` rechecks the scene and can issue one command. The host applies it, reports execution with `record_goal_step` and observes the result on a later tick. No message, LLM request or game action is dispatched by the core.

[Read the contract and replay instructions](docs/experience-goals.md). Run `python examples/goal_roles.py` to compare nine pairs of histories for Kristina, Bran and Onyx, including restarts and a control after erasure. Run `python examples/ferry.py` to see a past rescue and a promise compete for one choice.

## Scene memory for NPCs (1.16.0+)

`observe_scene` records what one character knows about a place, an encounter or a person. `scene_memory` returns confirmed facts, possible namesakes and unverified leads. Give an action optional `requires` conditions to check its recipient or location when planning and again before issuing a command.

[Record, correct and use scene evidence](docs/scene-memory.md). These operations use structured IDs supplied by the application and work without an LLM.

## Unified memory (1.17.0+)

Use `recall_memory` to find relevant observations, associations, expected outcomes and the active goal. Check a claim against just one episode, independently of what the cue brings to mind. Use `record_dream` for outgoing imagery and `observe_scene` with an explicit `episode_id` for historical evidence.

[Read the memory contract](docs/unified-memory.md). Run `python examples/memory_replay.py` to compare two histories after sleep, 36 intervening observations and a database restart.

## Autonomous memory neurons (1.18.0+)

Enable `memory_neurons=True` on a character to receive structured working memory on successful `ingest_message` calls and on `heartbeat_tick`. A character can remember an idea in silence. Automatic attention is off by default for existing profiles. Direct `recall_memory` always uses the neuron network.

The host can attach an intention to a reply with `remember_intention` and later confirm or withdraw it with `resolve_intention_memory`. [How a plan wakes up and how the network selects related evidence](docs/unified-memory.md#autonomous-attention).

## Memory sources and interpretations (1.20.0+)

Link a conversation event to the original kept by the host. A single delivered promise can have several interpretations and a separately verified outcome. [Read the contract](docs/memory-sources.md) or run `python examples/memory_sources.py` to replay three outcomes across sleep and a restart.

## Autonomous routing (1.21.0+)

Enable `memory_routing=True` to classify newly registered sources across nine zones and bring related memories back on input or heartbeat. [See the routing rules and host integration](docs/autonomous-memory.md). Run `python examples/autonomous_memory.py` to retrieve the first words of each speaker after sleep and a restart.

## A playable NPC scene

`examples/npc_scene.py` is a complete scene on the core alone: three NPCs, one world, one game
clock, no LLM. The scripted night checks perception, learned outcomes, a goal that changes the
world, a hand-over gated on a confirmed identity, quiet hours by the game's clock, an intention
that wakes at dawn and a restart.

```bash
python examples/npc_scene.py          # scripted night; every claim is checked with assert
python examples/npc_scene.py --play   # drive the same scene by hand
```

[What the game owns and what the core decides](docs/npc-scene.md).

## MCP server configuration

```yaml
mcp_servers:
  kristina-brain:
    command: "/path/to/venv/bin/brain-core-mcp"
    args: []
    env:
      BRAIN_CORE_DB: "/home/user/.local/share/kristina-brain/state.db"
      BRAIN_CORE_OLLAMA_MODEL: "glm-5.3-flash:cloud,qwen3:8b"
```

## License

Apache-2.0
