"""Repeatable neutral-object experiment in temporary, independent worlds."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore

CASES = {
    "first": ([], ["letter"]),
    "fourth": ([("letter", "warmth"), ("letter", "frustration"), ("letter", "neutral")], ["letter"]),
    "original": ([("letter", "warmth"), ("box", "frustration")], ["letter", "box"]),
    "swapped": ([("box", "warmth"), ("letter", "frustration")], ["letter", "box"]),
    "tie": ([("letter", "warmth"), ("box", "warmth")], ["letter", "box"]),
    "negative": ([("letter", "frustration")], ["letter"]),
    "neutral": ([("letter", "neutral")], ["letter"]),
}


async def present(core: AutonomousCore, name: str) -> None:
    episodes, objects = CASES[name]
    for index, (subject, reaction) in enumerate(episodes):
        uid = f"exp07-{index}"
        await core.process(dict(id=uid, type="lab_observation", text="На столе предмет.", objects=[subject]))
        await core.process(dict(id=uid + "-result", type="lab_observation", text="Наблюдение результата.",
                                consequence_of=uid, reaction=reaction, intensity=0 if reaction == "neutral" else 0.8))
    await core.process(dict(id="exp07-probe", type="lab_observation", text="На столе новое письмо."
                            if objects == ["letter"] else "На столе письмо и коробка.", objects=objects))


async def experiment() -> list[dict[str, Any]]:
    results = []
    with TemporaryDirectory() as folder:
        for name in CASES:
            clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
            async with AutonomousCore(Path(folder) / (name + ".db"), clock=clock) as core:
                await present(core, name)
                clock.advance(hours=1)
                row = await core.process(dict(type="tick", id="choice"))
                results.append(dict(case=name, sent=row["sent"], working=row["working"], **row["significance"]))
    return results
