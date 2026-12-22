"""Synthetic square scene. The same journal is replayed with and without a free opportunity."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.forecast_evidence import Inference, Observation, Question
from kristina_brain.independent_doubt import Belief, replay
from kristina_brain.self_inquiry import Tick
from kristina_brain.value_discovery import Study


def minute(n: int) -> datetime:
    return datetime(2000, 1, 1, tzinfo=UTC) + timedelta(minutes=n)


STUDY = Study("square", "bella", True)
CALL = Question(STUDY.scope, STUDY.observer, "carlo", True, "fall", "ambulance-called")
DOOR = replace(CALL, predicate="door-closed")
LEFT = replace(CALL, predicate="ambulance-left-with-carlo")
called = Observation("call", minute(1), minute(1), CALL, True)
closed = Observation("door", minute(2), minute(2), DOOR, True)
recall_call = Inference("recall-call", minute(3), minute(3), CALL, True)
recall_door = Inference("recall-door", minute(3), minute(3), DOOR, True)
departure = Inference("inferred-departure", minute(3), minute(3), LEFT, True)

RECORDS = (called, closed, recall_call, recall_door, departure)
BELIEFS = (
    Belief("first", minute(4), minute(4), "bella", 1, recall_call, "certain", (called,)),
    Belief("second", minute(4), minute(4), "bella", 1, recall_door, "certain", (closed,)),
    Belief("third", minute(4), minute(4), "bella", 1, departure, "certain", (called, closed)),
)


async def main() -> None:
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=FixedClock(minute(60)))
    await engine.start()
    try:
        free = Tick(minute(5), "free")
        cautious = (*BELIEFS[:2], replace(BELIEFS[2], confidence="tentative"))
        for label, beliefs, ticks in (
            ("Без свободного такта", BELIEFS, ()),
            ("Самопроверка", BELIEFS, (free,)),
            ("Изначально осторожная оценка", cautious, (free,)),
            ("После подсказки", BELIEFS, (Tick(minute(5), "prompt"), Tick(minute(6), "free"))),
        ):
            trace = await replay(engine, STUDY, records=RECORDS, beliefs=beliefs, ticks=ticks, at=minute(10))
            print(label, "записей", len(trace.evidence.records), "сомнений", len(trace.doubts))
            for review in trace.current:
                print(review.belief.claim.question.predicate, review.status, review.finding, review.inquiry)
    finally:
        await engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
