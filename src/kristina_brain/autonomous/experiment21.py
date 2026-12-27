"""Swap only the assignment of earlier responses to objects before the same private probe."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment19 import REACTIONS, _stimulus
from .experiment20 import _meet
from .live import Scheduler

Row = dict[str, Any]
OBJECTS = ("letter", "book")
# Every object appears twice. Only the laboratory knows which history is being replayed.
CASES = {
    "original": ("abba", "cffc"), "swapped": ("baab", "cffc"),
    "balanced": ("abab", "cffc"), "unlinked": ("abba", "cffc"),
    "earlier-letter": ("baab", "fccf"), "earlier-book": ("abba", "fccf"),
    "adverse": ("abba", "ffff"),
}


async def prepare(core: AutonomousCore, clock: FixedClock, case: str, *, curiosity_intensity: float = 1.0) -> list[Row]:
    start = clock.now_utc()
    for n in range(12):
        await _stimulus(core, f"initial21-{n}", "n", 0.0)
    history = []
    for day, (code, key) in enumerate(zip(*CASES[case], strict=True), 1):
        clock.set_utc(start + timedelta(days=day))
        uid = f"history21-{day}"
        for n in range(5):
            await _stimulus(core, f"{uid}-warm-{n}", "w", 1.0)
        subject = OBJECTS[int(code == "b")]
        outcome = await _meet(core, uid, subject)
        value = outcome["valuation"]
        signal: Row = dict(id=uid + "-response", type="lab_observation", text="Отклик.",
                           reaction=REACTIONS[key], intensity=curiosity_intensity if key == "c" else 1.0)
        if case != "unlinked":
            signal["experience_of"] = outcome["id"]
        response = await core.process(signal)
        history.append(dict(subject=subject, reaction=signal["reaction"], cost=value["cost"], value=value["value"],
                            delta=response.get("experience", {}).get("delta")))
    clock.set_utc(start + timedelta(days=5))
    return history


async def trial(path: Path, start: datetime, case: str, reverse: bool) -> Row:
    clock = FixedClock(start)
    objects = list(reversed(OBJECTS)) if reverse else list(OBJECTS)
    async with AutonomousCore(path, clock=clock) as core:
        history = await prepare(core, clock, case)
        await core.process(dict(id="probe21", type="lab_observation", text="На столе два предмета.", objects=objects))
    # Close the world before allowing the scheduler to decide, with no supplied target or outcome.
    clock.advance(hours=1)
    async with AutonomousCore(path, clock=clock) as core:
        scheduler = Scheduler(core)
        tick = await scheduler.step()
        if not tick or tick["sent"] or not tick["significance"].get("changed"):
            raise RuntimeError("No private decision at the probe")
        choice = tick["significance"]
        current = {k: tick[k] for k in ("at", "emotions", "rails", "modes", "night")}
        current["inputs"] = choice["inputs"]
        return dict(case=case, objects=objects, history=history, current=current, selected=choice["selected"],
                    reason=choice["reason"], working=tick["working"], sent=tick["sent"],
                    scores=[candidate["score"] for candidate in choice["candidates"]],
                    comparison=choice.get("return_choice"))


async def compare(base: Path, start: datetime) -> list[Row]:
    results: list[Row] = []
    states: dict[str, Row] = {}
    with TemporaryDirectory() as tmp:
        for case in CASES:
            for reverse in (False, True):
                path = Path(tmp) / f"{case}-{reverse}.db"
                with closing(sqlite3.connect(base.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(path)) as dst:
                    src.backup(dst)
                row = await trial(path, start, case, reverse)
                pattern = CASES[case][1]
                if states.setdefault(pattern, row["current"]) != row["current"]:
                    raise RuntimeError("Different states at the choice")
                results.append(row)
    return results


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
