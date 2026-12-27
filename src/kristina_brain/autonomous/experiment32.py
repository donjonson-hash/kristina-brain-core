"""Hold the number of confirmations constant and move the miss from last to first."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment24 import _copy
from .experiment27 import prepare
from .experiment28 import next_scene
from .experiment31 import encounter
from .live import Scheduler

Row = dict[str, Any]
# A single matched operating point between the two estimated inspection thresholds.
CURIOSITY = 0.795
HISTORIES = (("late_miss", "++++-"), ("early_miss", "-++++"))
PROBES = (("", CURIOSITY, None), ("free_", None, None), ("reread_", CURIOSITY, 4))


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.db"
        _copy(base, shared)
        initial = await prepare(shared, start)
        for label, outcomes in HISTORIES:
            path = Path(tmp) / f"{label}.db"
            _copy(shared, path)
            at = initial
            history = []
            for day, outcome in enumerate(outcomes, 1):
                event = await encounter(path, at, day, outcome == "+")
                expected = "confirmed" if outcome == "+" else "absent"
                if event["trace"][-1]["status"] != expected or event["after"].get("status") != "ready":
                    raise RuntimeError(f"Missing verified observation on day {day} of {label}")
                history.append(event)
                at = await next_scene(path, at, suffix=f"32-{day}")
            # Each probe starts from the same five committed readings, including the free control.
            for prefix, curiosity, message in PROBES:
                case = prefix + label
                branch = Path(tmp) / f"probe-{case}.db"
                _copy(path, branch)
                sixth = await encounter(branch, at, 6, True, curiosity=curiosity, message=message)
                rows.append(dict(case=case, history=history, sixth=sixth))
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
