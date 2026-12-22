"""Private paired choices about a manuscript. All inputs and observations are synthetic."""
from __future__ import annotations

import asyncio
import runpy
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal

from kristina_brain.self_inquiry import Tick
from kristina_brain.self_responsibility import (
    Acknowledgment,
    Change,
    Frame,
    Recall,
    Situation,
    audit,
    compare,
    freeze,
)
from kristina_brain.self_review import Observed

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("self_promise.py")))
day, hour = PREVIOUS["day"], PREVIOUS["hour"]


@asynccontextmanager
async def experiment() -> AsyncIterator[tuple[Frame, Frame]]:
    async with PREVIOUS["scenario"]() as scene:
        plan = scene.data.prospects[-1]
        terms = PREVIOUS["proposal"](plan)
        clock = (*scene.data.ticks, Tick(hour(plan, 7), "free"), Tick(hour(plan, 9), "free"))
        source = replace(scene.data, ticks=clock)
        initial = await scene.read(terms, at=hour(plan, 4))
        assert initial.review is not None
        saved = await scene.engine.memory_source("life", source_id="feedback")
        state = await scene.engine.store.load_fast_state("life")

        async def branch(choice: str) -> Frame:
            answer = PREVIOUS["answer"](initial.review, choice)
            return await freeze(scene.engine, source, terms=terms, answers=(answer,), at=hour(plan, 13),
                                forecasts=(scene.forecast,), positions=(scene.acceptance,))

        control, pledged = await branch("decline"), await branch("accept")
        assert await scene.engine.memory_source("life", source_id="feedback") == saved
        assert await scene.engine.store.load_fast_state("life") == state
        yield control, pledged


def situation(frame: Frame) -> Situation:
    plan = frame.review.terms.wish.prospect
    return Situation("chapter-conditions", hour(plan, 11), hour(plan, 11), plan, 0.6, 0.0, "both", True)


def recall(frame: Frame, version: int = 1) -> Recall:
    promise = frame.promise
    assert promise is not None
    now = hour(frame.review.terms.wish.prospect, 12)
    return Recall("remembered", now, now, promise, promise.owner, version, True)


def change(frame: Frame, kind: Literal["except_deadline", "release"]) -> Change:
    promise = frame.promise
    assert promise is not None
    now = hour(frame.review.terms.wish.prospect, 6)
    return Change("grounds-" + kind, now, now, promise, promise.owner, 2, kind, True)


def observe(frame: Frame, *, work: bool) -> Observed:
    # A separate synthetic observation, never copied from predicted scores.
    scene = frame.review.terms.wish.prospect.scene
    fact: Observed = PREVIOUS["DEMO"]["choose"](scene, 77, deadline=work)
    return fact


def acknowledge(frame: Frame, fact: Observed) -> Acknowledgment:
    assert frame.promise is not None
    return Acknowledgment("personal-account", day(79), day(79), frame.promise, frame.promise.owner, 1, fact, True)


async def main() -> None:
    async with experiment() as (control, pledged):
        local = situation(pledged)
        remembered = recall(pledged)
        work, pause = observe(pledged, work=True), observe(pledged, work=False)
        forced = replace(work, case=replace(work.case, free=False))
        regular = compare(pledged, local, recall=remembered)
        without = compare(control, local)
        assert without.effective == regular.baseline
        urgent = compare(pledged, replace(local, first_value=0.9, second_value=-0.5), recall=remembered)
        blocked = compare(pledged, replace(local, availability="first_only"), recall=remembered)
        revised = compare(pledged, local, changes=(change(pledged, "except_deadline"),), recall=recall(pledged, 2))
        released = compare(pledged, local, changes=(change(pledged, "release"),))
        for pair, fact, account in ((without, work, None), (regular, pause, None),
                                    (urgent, work, acknowledge(pledged, work)), (blocked, forced, None),
                                    (revised, work, None), (released, work, None)):
            result = audit(pair, at=day(80), observations=(fact,), account=account)
            scores = pair.effective
            print(pair.state, (round(scores.first, 2), round(scores.second, 2)) if scores else None,
                  scores.choice(local.prospect) if scores else None, fact.case.act.aim, result.outcome)


if __name__ == "__main__":
    asyncio.run(main())
