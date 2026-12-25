"""Commit a prediction, reopen the world, then supply an independent controlled outcome."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore

# History and silence are fixed before the final outcome is introduced.
HISTORY: dict[str, tuple[tuple[int, ...], int]] = {
    "cold": ((), 0),
    "recent": ((1, 1), 0),
    "rested": ((1, 1), 12),
    "unexpected": ((1, 1), 12),
    "mixed": ((0, 1), 12),
    "long": ((3, 3), 0),
}
TARGET = "exp09-probe"


def contact(uid: str, turns: int) -> dict[str, Any]:
    return dict(id=uid + "-result", type="lab_observation", text="Наблюдение завершено.",
                consequence_of=uid, contact_turns=turns)


async def forecast(core: AutonomousCore, clock: FixedClock, case: str) -> dict[str, Any]:
    async def show(uid: str) -> dict[str, Any]:
        return await core.process(dict(id=uid, type="lab_observation", text="На столе письмо.", objects=["letter"]))

    history, pause = HISTORY[case]
    for i, count in enumerate(history):
        uid = f"exp09-trial-{i}"
        await show(uid)
        await core.process(contact(uid, count))
    clock.advance(hours=pause)
    return dict((await show(TARGET))["anticipation"])


async def outcome(core: AutonomousCore, case: str) -> dict[str, Any]:
    return await core.process(contact(TARGET, {"unexpected": 8, "long": 3}.get(case, 1)))


async def experiment() -> list[dict[str, Any]]:
    results = []
    with TemporaryDirectory() as folder:
        for name in HISTORY:
            clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
            path = Path(folder) / (name + ".db")
            async with AutonomousCore(path, clock=clock) as core:
                prediction = await forecast(core, clock, name)
            clock.advance(minutes=1)
            async with AutonomousCore(path, clock=clock) as resumed:
                result = await outcome(resumed, name)
                results.append(dict(case=name, anticipation=prediction, valuation=result["valuation"],
                                    review=result.get("review")))
    return results
