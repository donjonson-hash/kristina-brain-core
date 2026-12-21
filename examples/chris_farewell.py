"""Synthetic offline probe. The explicit labels below are not the original 18 replies."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.cognitive_autonomy import Assessment, Candidate, Decision, Intent, Meaning, Probe, Public
from kristina_brain.cognitive_input import load_fact
from kristina_brain.reappraisal import Mark
from kristina_brain.recovery import Signal, at_time
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading

ROUTE = "До встречи, Алекс. Придумаю маршрут."
WRITE = "До встречи, Алекс. Напишу тебе."
BOTH = "До встречи, Алекс. Придумаю маршрут и напишу тебе."
WARM = "До встречи, Алекс. Придумаю маршрут. Мне было очень хорошо с тобой."
BYE = "До встречи, Алекс."

# Complete manual readings, fixed independently of the intent under test.
LABELS = {
    ROUTE: Meaning(content=frozenset({"farewell"}), disclosed=frozenset(), commitments=frozenset({"plan_route"})),
    WRITE: Meaning(content=frozenset({"farewell"}), disclosed=frozenset(), commitments=frozenset({"write_first"})),
    BOTH: Meaning(content=frozenset({"farewell"}), disclosed=frozenset(),
                  commitments=frozenset({"plan_route", "write_first"})),
    WARM: Meaning(content=frozenset({"farewell"}), disclosed=frozenset({"warmth"}), commitments=frozenset({"plan_route"})),
    BYE: Meaning(content=frozenset({"farewell"}), disclosed=frozenset(), commitments=frozenset()),
}


def annotate(candidate: Candidate) -> Assessment:
    label = LABELS.get(candidate.text)
    reading = Public(speaker="chris", recipient="alex", meaning=label) if label is not None else None
    return Assessment(candidate=candidate, reviewer="manual", reading=reading)


async def freeze(*, days: int = 0, burden: int = 8, accepted: bool = False) -> Decision:
    clock = FixedClock(datetime(2000, 1, 1, tzinfo=UTC))
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=clock)
    await engine.start()
    try:
        await engine.ingest_message(scope_id="scene", event_id="bye", user_input="До встречи, Крис.")
        source = MemorySource(source_id="turn", observer_id="chris", author_id="alex", channel="observation",
                              event_id="bye", kind="synthetic", occurred_at=clock.now_utc())
        await engine.record_memory_source("scene", source=source)
        fact = await load_fact(engine, scope="scene", source_id="turn")
        clock.advance(minutes=1)
        note = MemoryInterpretation(source_id="turn", source_revision=fact.revision, interpretation_id="emotion",
                                    expected_version=0, zone="emotional", meaning_id="parting")
        await engine.interpret_memory("scene", interpretation=note)
        mark = Mark("scene", note, clock.now_utc(), Reading(burden, Ratings(4, 9, 2)), "parting")
        at = clock.advance(minutes=1)
        signal = Signal("scene", "chris", "alex", "turn", fact.revision, "report", at, at, "acceptance", accepted)
        experience = await at_time(engine, scope="scene", observer="chris", recipient="alex", source_id="turn",
                                   at=clock.advance(hours=24 * days + 1), marks=[mark], signals=[signal])
        assert experience is not None

        # Core fixture supplied before any candidate. No inference from the assessment table.
        selected = Meaning(content=frozenset({"farewell"}), disclosed=frozenset(), commitments=frozenset({"plan_route"}))
        intent = Intent(feelings=frozenset({"warmth"}), allowed=frozenset(), choice="speak", selected=selected)
        return Decision(fact, experience, 1, intent)
    finally:
        await engine.shutdown()


def candidate(text: str) -> Candidate:
    return Candidate(speaker="chris", recipient="alex", text=text)


def render_line(text: str) -> Callable[[Public], Candidate]:
    def render(_: Public) -> Candidate:
        return candidate(text)
    return render


async def main() -> None:
    probe = Probe(await freeze())
    for text in (ROUTE, WRITE, BOTH, BYE, WARM, "Посмотрим."):
        result = probe.attempt(generator="fixture", render=render_line(text), assess=annotate)
        print(result.status, text)
    print("Confirmed statements", len(probe.said))


if __name__ == "__main__":
    asyncio.run(main())
