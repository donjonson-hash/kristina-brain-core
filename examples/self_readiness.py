"""Stage 11: reproducible synthetic journal in RAM. No models, persistent memory or messages."""
from __future__ import annotations

import asyncio
import runpy
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.cognitive_input import load_fact
from kristina_brain.reappraisal import Mark
from kristina_brain.recovery import Signal
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading
from kristina_brain.self_readiness import Budget, Log, at_time
from kristina_brain.self_review import Observed

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("self_review.py")))
OWNER, day = PREVIOUS["OWNER"], PREVIOUS["day"]
EVENT = "event-45"


def inputs(*, own_gallery: bool = False) -> Log:
    studio, trip, gallery = PREVIOUS["opportunities"]()
    rows = PREVIOUS["CONTROL"]["history"]()
    freeze = PREVIOUS["freeze"]
    plans = (freeze(studio, rows[:-2]), freeze(trip, rows[:-1]), freeze(gallery, rows))
    acts = (Observed(rows[-2].case, day(40)), Observed(rows[-1].case, day(45)),
            PREVIOUS["observe"](gallery, 50, own=own_gallery))
    return Log(OWNER, rows, PREVIOUS["CLOCK"], plans, acts)


@dataclass(frozen=True)
class Scene:
    engine: BrainEngine
    clock: FixedClock
    log: Log
    marks: tuple[Mark, ...]
    accepted: Signal
    budget: Budget


@asynccontextmanager
async def scenario() -> AsyncIterator[Scene]:
    clock = FixedClock(day(46))
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=clock)
    await engine.start()
    try:
        log = inputs()
        marks = []
        for i, (key, effect) in enumerate((("feedback", None), ("explanation", -0.5), ("conflict", 0.75))):
            if i:
                clock.advance(hours=24 * (7 if i == 1 else 2))
            event = f"observation-{i}"
            await engine.ingest_message(scope_id=OWNER.scope, event_id=event, user_input="Synthetic")
            source = MemorySource(source_id=key, event_id=event, author_id="visitor", observer_id=OWNER.observer,
                                  channel="observation", kind="synthetic", occurred_at=clock.now_utc())
            await engine.record_memory_source(OWNER.scope, source=source)
            fact = await load_fact(engine, scope=OWNER.scope, source_id="feedback")
            note = MemoryInterpretation(source_id="feedback", source_revision=fact.revision, expected_version=i,
                                        zone="emotional", interpretation_id=f"note-{i}", meaning_id=key,
                                        basis_source_id=key if i else None)
            clock.advance(minutes=1)
            await engine.interpret_memory(OWNER.scope, interpretation=note)
            marks.append(Mark(OWNER.scope, note, clock.now_utc(), Reading(8 if not i else None, Ratings()),
                              "trip", effect))
        accepted = Signal(OWNER.scope, OWNER.observer, "visitor", "feedback", fact.revision,
                          "acceptance", day(47), day(47), "acceptance", True)
        target = log.find(EVENT, day(51))
        if target is None:
            raise ValueError("missing synthetic finding")
        budget = Budget(target, fact, OWNER.observer, 1, "private-estimate", day(51), day(51),
                        capacity=0.8, limit=0.6, effort=0.25, sensitivity=0.5)
        yield Scene(engine, clock, log, tuple(marks), accepted, budget)
    finally:
        await engine.shutdown()


async def main() -> None:
    async with scenario() as scene:
        for instant in (day(52), day(54), day(56), day(3706)):
            result = await at_time(scene.engine, scene.log, event=EVENT, at=instant,
                                   budgets=[scene.budget], marks=scene.marks, signals=[scene.accepted])
            assert result.experience and result.margin and result.finding and result.experience.acceptance
            print(instant.date(), result.finding.current, "принятие", result.experience.acceptance.value,
                  "тяжесть", result.experience.view.burden, "запас", round(result.margin[0], 3), result.status)


if __name__ == "__main__":
    asyncio.run(main())
