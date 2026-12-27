"""Reconsider attention after each new observation while preserving the original sources."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experience import _intact
from .experiment19 import REACTIONS, _stimulus
from .experiment20 import _meet
from .experiment21 import OBJECTS, prepare
from .live import Scheduler

Row = dict[str, Any]
# Fixed in advance. No choice or prediction changes the laboratory schedule.
SHIFT = [(0, "f"), (1, "c")] * 5
RETURN = [(1, "f"), (0, "c")] * 5
SCHEDULES = {
    "original": SHIFT + RETURN,
    "swapped": SHIFT + RETURN,
    "book_only": [(0, "f")] + [(1, "c")] * 5,
    "letter_only": SHIFT[:7] + [(0, "c")] * 13,
}


async def _probe(core: AutonomousCore, clock: FixedClock, step: int) -> Row:
    objects = list(OBJECTS if step % 2 == 0 else reversed(OBJECTS))
    await core.process(dict(id=f"probe22-{step}", type="lab_observation",
                            text="На столе два предмета.", objects=objects))
    clock.advance(hours=1)
    tick = await Scheduler(core).step()
    if not tick or tick["sent"] or not tick["significance"].get("changed"):
        raise RuntimeError(f"Missing private choice at {step}")
    choice = tick["significance"]
    if not choice.get("return_choice"):
        raise RuntimeError(f"Unmatched measurements at {step}: {choice['reason']}")
    current = {k: tick[k] for k in ("at", "emotions", "rails", "modes", "night")}
    current["inputs"] = choice["inputs"]
    return dict(step=step, current=current, selected=choice["selected"], reason=choice["reason"],
                comparison=choice["return_choice"], working=tick["working"], sent=tick["sent"],
                evidence=[e["outcome"] for candidate in choice["candidates"] for e in candidate["evidence"]])


async def _encounter(core: AutonomousCore, uid: str, subject: str, reaction: str) -> Row:
    for n in range(5):
        await _stimulus(core, f"{uid}-warm-{n}", "w", 1.0)
    result = await _meet(core, uid, subject)
    signal = await core.process(dict(id=uid + "-response", type="lab_observation", text="Отклик.",
                                     experience_of=result["id"], reaction=REACTIONS[reaction], intensity=1.0))
    return dict(signal["experience"])


async def trial(path: Path, start: datetime, case: str) -> Row:
    clock = FixedClock(start)
    objects = OBJECTS[::-1] if case == "swapped" else OBJECTS
    schedule = SCHEDULES[case]
    async with AutonomousCore(path, clock=clock) as core:
        await prepare(core, clock, "swapped" if case == "swapped" else "original")
        initial = await _probe(core, clock, 0)
    trace = [initial]
    expected = {f"history21-{i}-result" for i in range(1, 5)}
    first: Row = {}
    for step, (index, key) in enumerate(schedule, 1):
        clock.set_utc(start + timedelta(days=5 + 2 * step - 1))
        async with AutonomousCore(path, clock=clock) as core:
            signal = await _encounter(core, f"change22-{step}", objects[index], key)
            if step == 1:
                first = signal
            clock.advance(hours=24)
            row = await _probe(core, clock, step)
            expected.add(signal["outcome"])
            if set(row["evidence"]) != expected or len(row["evidence"]) != len(expected):
                raise RuntimeError("An earlier episode was lost")
            trace.append(dict(row, subject=objects[index], reaction=REACTIONS[key]))
    async with AutonomousCore(path, clock=clock) as core:
        saved = await core._db.linked_response(first["outcome"])
        if saved != first or not await _intact(core._db, first, clock.now_utc()):
            raise RuntimeError("The original response did not survive a restart")
    return dict(case=case, preserved=True, trace=trace)


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        for case in SCHEDULES:
            path = Path(tmp) / f"{case}.db"
            with closing(sqlite3.connect(base.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(path)) as dst:
                src.backup(dst)
            rows.append(await trial(path, start, case))
    for a, b in zip(rows[0]["trace"], rows[1]["trace"], strict=True):
        if a["current"] != b["current"]:
            raise RuntimeError("State mismatch in the mirrored histories")
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
