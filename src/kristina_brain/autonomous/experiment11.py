"""Hold the forecast fixed and independently vary waiting time and contact size."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment09 import contact

CASES = {"regular": (1, 1), "delayed": (720, 1), "long": (1, 3), "both": (720, 3)}


async def trial(path: Path, start: datetime, case: str) -> dict[str, Any]:
    """Use only disposable lab worlds. Reopen after committing the ninth prediction."""
    clock = FixedClock(start)
    async with AutonomousCore(path, clock=clock) as core:
        for number in range(1, 10):
            uid = f"exp11-{number}"
            seen = await core.process(dict(id=uid, type="lab_observation", text="На столе письмо.", objects=["letter"]))
            if number == 9:
                break
            clock.advance(minutes=1)
            outcome = await core.process(contact(uid, 1))
            if number == 3:
                first_review = outcome["review"]
            clock.advance(minutes=269)
    minutes, turns = CASES[case]
    clock.advance(minutes=minutes)
    async with AutonomousCore(path, clock=clock) as core:
        result = await core.process(contact(uid, turns))
    return dict(case=case, delay_minutes=minutes, turns=turns, first_review=first_review,
                anticipation=seen["anticipation"], valuation=result["valuation"], review=result["review"])


async def experiment() -> list[dict[str, Any]]:
    with TemporaryDirectory() as folder:
        start = datetime(2026, 12, 25, 9, tzinfo=UTC)
        return [await trial(Path(folder) / (case + ".db"), start, case) for case in CASES]
