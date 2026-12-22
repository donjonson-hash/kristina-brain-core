"""A reported preference can inform a new forecast without proving a future outcome."""
from __future__ import annotations

import asyncio
import runpy
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.cognitive_input import load_fact
from kristina_brain.forecast_evidence import (
    Inference,
    Observation,
    Question,
    Revision,
    Testimony,
    collect,
    replay,
)
from kristina_brain.voluntary_restraint import Contrast, Outlook

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("voluntary_restraint.py")))
stage23 = PREVIOUS["PREVIOUS"]
day = PREVIOUS["day"]


@asynccontextmanager
async def journal() -> AsyncIterator[BrainEngine]:
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=FixedClock(day(110)))
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def statement(engine: BrainEngine, question: Question, author: str, text: str, *,
                    key: str = "feedback25", when: int = 94) -> Testimony:
    event = f"turn-{key}"
    await engine.ingest_message(scope_id=question.scope, event_id=event, user_input=text)
    src = MemorySource(source_id=key, observer_id=question.observer, author_id=author,
                       channel="observation", event_id=event, occurred_at=day(when), kind="synthetic")
    await engine.record_memory_source(question.scope, source=src)
    fact = await load_fact(engine, scope=question.scope, source_id=key)
    return Testimony(f"reading-{key}", day(when), day(when + 1), question, True, fact)


async def feedback(engine: BrainEngine, initial: Outlook) -> Revision:
    p = initial.view.proposal
    note = await statement(engine, Question.about(p, "agency"), p.parties.recipient,
                           "Со списком я могу сама выбирать, в каком порядке сверять текст.")
    return Revision("revised-agency", day(96), day(96), initial, initial.author, note, Contrast(0, 0))


async def main() -> None:
    async with journal() as engine:
        called = Question("square", "bella", "carlo", True, "fall", "ambulance-called")
        taken = replace(called, predicate="transported")
        records = (Observation("call", day(1), day(1), called, True),
                   Inference("guess", day(2), day(2), taken, True))
        evidence = await collect(engine, records, at=day(3))
        print("Вызов", evidence.status(called), "Перевозка", evidence.status(taken))

        data = await stage23["experiment"]()
        p = stage23["propose"](stage23["source"](data))
        initial: Outlook = PREVIOUS["outlook"](p)
        change = await feedback(engine, initial)
        assert initial.view.contact and initial.view.assistance
        for cut in (94, 96, 97, 99):
            trace = await replay(engine, stage23["source"](data, cut), p, initial=initial,
                                 contacts=(initial.view.contact,), assistance=(initial.view.assistance,),
                                 preferences=PREVIOUS["history"](p), records=(change.testimony,), revisions=(change,))
            result = trace.decision.current
            print(cut, len(trace.evidence.records), trace.decision.choice,
                  round(result.margin.low, 3) if result and result.margin else None,
                  trace.evidence.status(change.testimony.question))


if __name__ == "__main__":
    asyncio.run(main())
