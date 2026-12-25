"""Paired contact trials with equal numbers of neutral registrations and no supplied valence."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore

# Prior exchanges with another object, current exchanges, current object.
CASES = {
    "quiet": (0, 1, "letter"),
    "recent_contact": (4, 1, "letter"),
    "zero": (0, 0, "letter"),
    "renamed": (0, 1, "box"),
}


async def present(core: AutonomousCore, case: str) -> dict[str, Any]:
    history, turns, subject = CASES[case]

    async def pair(uid: str, obj: str, count: int) -> dict[str, Any]:
        await core.process(dict(type="lab_observation", id=uid, objects=[obj], text="На столе предмет."))
        return await core.process(dict(type="lab_observation", id=uid + "-result",
                                       consequence_of=uid, contact_turns=count, text="Наблюдение завершено."))

    await pair("exp08-prior", "other", history)
    result = await pair("exp08-scene", subject, turns)
    await core.process(dict(id="exp08-probe", type="lab_observation", text="На столе предмет.", objects=[subject]))
    return dict(result["valuation"])


async def experiment() -> list[dict[str, Any]]:
    results = []
    with TemporaryDirectory() as folder:
        for name in CASES:
            clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
            async with AutonomousCore(Path(folder) / (name + ".db"), clock=clock) as core:
                measurement = await present(core, name)
                clock.advance(hours=1)
                row = await core.process(dict(type="tick", id="choice"))
                results.append(dict(case=name, measurement=measurement, attention=row["significance"], sent=row["sent"]))
    return results
