"""Equal contacts under all ordered pairs of five existing background reactions."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment09 import contact

Row = dict[str, Any]
PAIRS = "ww ff nn cc cw sf ss wc cf ws ns fc sw fn wn nf cn fs wf sc fw nc nw cs sn".split()
REACTIONS = dict(c="curiosity", w="warmth", f="frustration", s="concern", n="neutral")
MATCHED = (("c", 0.5), ("w", 2 / 7), ("s", 1.0), ("n", 1.0))
CASES = ("forward", "reverse")


async def _stimulus(core: AutonomousCore, uid: str, key: str, intensity: float) -> None:
    await core.process(dict(id=uid, type="lab_observation", text="Фон.",
                            reaction=REACTIONS[key], intensity=intensity))


async def _contact(core: AutonomousCore, clock: FixedClock, uid: str) -> Row:
    seen = await core.process(dict(id=uid, type="lab_observation", text="На столе письмо.", objects=["letter"]))
    issued = seen["affect_forecast"]
    clock.advance(minutes=1)
    outcome = await core.process(contact(uid, 3))
    check = outcome["affect_value"]
    if (check["status"] != "reviewed" or issued["baselines"][2] != check["baseline"]
            or issued["branches"].get("3/60", {}) != check["issued"]):
        raise RuntimeError("The original conditional prediction was not preserved")
    return dict(scales=seen["after"], reserve=issued["reserve"], contact_reserve=outcome["valuation"]["before"]["v_cognitive"],
                result=check)


async def compare(path: Path, start: datetime, case: str) -> Row:
    clock = FixedClock(start)
    order = PAIRS if case == "forward" else list(reversed(PAIRS))
    trace = []
    async with AutonomousCore(path, clock=clock) as core:
        for i in range(12):
            await _stimulus(core, f"initial19-{i}", "n", 0.0)
        for day, pair in enumerate(order, 1):
            clock.set_utc(start + timedelta(days=day))
            for i, key in enumerate(pair):
                await _stimulus(core, f"background19-{day}-{i}", key, 0.0 if key == "n" else 1.0)
            trace.append(dict(step=day, pair=pair, **await _contact(core, clock, f"letter19-{day}")))
    matched = []
    contrasts = []
    with TemporaryDirectory() as tmp:
        for key, intensity in (*MATCHED, ("ww", 1.0), ("ff", 1.0)):
            branch = Path(tmp) / f"{key}.db"
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(branch)) as dst:
                src.backup(dst)
            clock = FixedClock(start + timedelta(days=len(order) + 1))
            async with AutonomousCore(branch, clock=clock) as core:
                if len(key) == 2:
                    await _stimulus(core, "same19-1", key[0], intensity)
                    await _stimulus(core, "same19-2", key[1], intensity)
                    contrasts.append(dict(reaction=REACTIONS[key[0]], intensity=intensity,
                                          **await _contact(core, clock, "letter19-matched")))
                    continue
                await _stimulus(core, "same19-1", "n", 0.0)
                await _stimulus(core, "same19-2", key, intensity)
                matched.append(dict(reaction=REACTIONS[key], intensity=intensity,
                                    **await _contact(core, clock, "letter19-matched")))
    if (len({(r["reserve"], r["contact_reserve"]) for r in trace + matched + contrasts}) != 1
            or len({r["scales"]["loneliness"] for r in matched}) != 1):
        raise RuntimeError("Unmatched control states")
    return dict(case=case, trace=trace, matched=matched, contrasts=contrasts)


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        return [await compare(Path(tmp) / f"{case}.db", datetime(2026, 1, 1, 14, tzinfo=UTC), case)
                for case in CASES]
