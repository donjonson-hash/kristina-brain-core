"""Matched laboratory histories. Only the interval to the ninth outcome differs."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment09 import contact


async def sequence(path: Path, start: datetime, *, delayed: bool) -> list[dict[str, Any]]:
    """Run only against temporary lab worlds. No state overrides or appraisal inputs."""
    rows = []
    clock = FixedClock(start)
    for number in range(1, 11):
        uid = f"exp10-{number}"
        async with AutonomousCore(path, clock=clock) as core:
            seen = await core.process(dict(id=uid, type="lab_observation", text="На столе письмо.", objects=["letter"]))
            forecast = seen["anticipation"]
        delay = 720 if delayed and number == 9 else 1
        clock.advance(minutes=delay)
        async with AutonomousCore(path, clock=clock) as core:
            observed = await core.process(contact(uid, 1))
        rows.append(dict(encounter=number, delay_minutes=delay, anticipation=forecast,
                         actual=observed["valuation"]["value"], review=observed.get("review")))
        clock.advance(minutes=269)
    return rows


async def experiment() -> list[dict[str, Any]]:
    results = []
    with TemporaryDirectory() as folder:
        for name in ("regular", "delayed"):
            rows = await sequence(Path(folder) / (name + ".db"), datetime(2026, 12, 25, 9, tzinfo=UTC),
                                  delayed=name == "delayed")
            results.append(dict(case=name, encounters=rows))
    return results
