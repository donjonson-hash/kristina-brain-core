"""Synthetic offline recall fixture. The host keeps the original outside Brain Core."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource, PersonaProfile
from kristina_brain.affect_circuit import Risk, Stimulus, replay
from kristina_brain.affect_contour import Step
from kristina_brain.affect_shadow import Episode
from kristina_brain.recall_agents import Catalog, Link, Original, Reference, Request, Thread, consider

BASE = dict(
    energy=0.63, happiness=0.52, curiosity=0.59, anxiety=0.31, loneliness=0.30, creativity=0.58, irritation=0.13
)
START = datetime(2026, 1, 1, 20, tzinfo=UTC)
DUE = datetime(2026, 1, 2, 8, tzinfo=UTC)
SCOPE = "lab"
WORDS = "Завтра утром я хочу уточнить у тебя маршрут прогулки."


@asynccontextmanager
async def _session(path: Path, clock: FixedClock) -> AsyncIterator[BrainEngine]:
    profile = PersonaProfile(persona_id="a", display_name="A", memory_routing=True, memory_neurons=True)
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=profile, clock=clock)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def prepare(
    path: Path, *, relation: str = "clarified-with", recipient: str = "b", requires: list[dict[str, str]] | None = None
) -> None:
    """Seed a fresh local database and simulate a single receipt from the host."""
    clock = FixedClock(START)
    async with _session(path, clock) as brain:
        reply = await brain.record_assistant_reply(
            scope_id=SCOPE, reply_id="reply1", reply_text=WORDS, memory_cues=["route"]
        )
        assert reply["accepted"]
        source = MemorySource(
            source_id="line1",
            event_id="reply1",
            channel="reply",
            observer_id="a",
            author_id="a",
            kind="statement",
            delivery_id="receipt1",
            occurred_at=START,
        )
        saved = await brain.record_memory_source(SCOPE, source=source)
        original = {"scope": SCOPE, "recipient": "b", "source": saved["source"], "text": WORDS, "version": 1}
        with path.with_suffix(".json").open("x", encoding="utf-8") as file:
            json.dump(original, file, ensure_ascii=False)
        plan = await brain.remember_intention(
            SCOPE,
            reply_id="reply1",
            intention_id="ask1",
            topic="route",
            not_before=DUE,
            target={"subject": "route", "relation": relation, "value": recipient},
            requires=requires,
        )
        assert plan["applied"]
        for i in range(1, 37):
            clock.set_utc(START + timedelta(minutes=i))
            recorded = await brain.ingest_message(scope_id=SCOPE, event_id=f"later{i}", user_input=f"Страница {i}.")
            assert recorded["event_applied"]
        await brain.run_sleep_consolidation(SCOPE)


@asynccontextmanager
async def reopen(path: Path) -> AsyncIterator[BrainEngine]:
    """Open the same snapshot next morning with a fresh engine and no new messages."""
    async with _session(path, FixedClock(DUE)) as brain:
        yield brain


THREAD = Thread(scope=SCOPE, observer="a", recipient="b")


def journal(path: Path) -> Original:
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    raw = data["source"]
    source = MemorySource.model_validate({k: raw[k] for k in MemorySource.model_fields})
    ref = Reference(
        thread=Thread(scope=data["scope"], observer=source.observer_id, recipient=data["recipient"]),
        source=source,
        revision=raw["revision"],
        version=data["version"],
    )
    return Original(ref=ref, text=data["text"])


def quiet(*, risk=None, threshold=0.62):
    values = dict(BASE, energy=0.75, curiosity=0.90, irritation=0.0)
    step = Step(Episode(SCOPE, "morning", DUE, ()), 0)
    return replay(
        [Stimulus(step, "a", "b", risk)],
        scope=SCOPE,
        observer="a",
        recipient="b",
        start=DUE,
        initial=values,
        baseline=BASE,
        threshold=threshold,
    )[0]


async def experiment(path: Path) -> dict:
    await prepare(path)
    async with reopen(path) as brain:
        baseline = await brain.recall_memory(SCOPE, limit=7)
        state = await brain.store.get_expectation_state(SCOPE)
        assert state is not None
        request = Request(request_id="quiet", thread=THREAD, revision=state["rev"], at=DUE, event_id="morning")
        ref = journal(path).ref
        link = Link(ref=ref, registered=START, episode="walk", ask_id="ask1")
        catalog = Catalog(thread=THREAD, revision=state["rev"], at=DUE, links=(link,))

        async def read(wanted: Reference) -> Original | None:
            return journal(path) if wanted == ref else None

        comparison = await consider(quiet(), request, catalog, read, brain.store)
        held = await consider(quiet(risk=Risk("separate", 0.8)), request, catalog, read, brain.store)
        packet = comparison.memory
        assert packet.status == "complete" and packet.selected[0].fragment == journal(path).text
        assert comparison.grounds == ("line1",)
        assert state == await brain.store.get_expectation_state(SCOPE)
        return {
            "synthetic": True,
            "distractors": 36,
            "sleep_and_restart": True,
            "baseline_sources": [r.get("source_id") for r in baseline["working"]],
            "status": packet.status,
            "revision": request.revision,
            "registered": packet.indexed,
            "candidates": [(c.sid, c.agents, c.reason, c.ready) for c in packet.candidates],
            "resolved": packet.resolved,
            "considered": packet.considered,
            "grounds": comparison.grounds,
            "without_memory": asdict(comparison.control.initiative),
            "with_memory": asdict(comparison.informed.initiative),
            "independent_risk": asdict(held.informed.initiative),
        }


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(asyncio.run(experiment(Path(directory) / "test.db")), indent=2))
