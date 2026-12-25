"""Controlled recurrences, inverted outcomes and an uninformative control in separate worlds."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment09 import contact
from .experiment19 import REACTIONS, _stimulus

Row = dict[str, Any]
CASES = ("repeat", "inverted", "control")
# Prescribed by the lab. The engine receives no corresponding label with the response.
ORDER = "cwfs" "fswc" "cwfs" "c"
OUTCOMES = {"repeat": "1001" "0101" "1001" "0",
            "inverted": "0110" "1010" "0110" "1",
            "control": "1001" "1010" "1001" "0"}


async def _meet(core: AutonomousCore, uid: str, obj: str) -> Row:
    await core.process(dict(id=uid, type="lab_observation", text="Предмет на столе.", objects=[obj]))
    return await core.process(contact(uid, 1))


async def compare(path: Path, start: datetime, case: str) -> Row:
    clock = FixedClock(start)
    trace = []
    async with AutonomousCore(path, clock=clock) as core:
        for n in range(12):
            await _stimulus(core, f"initial20-{n}", "n", 0.0)
        for day, (key, match) in enumerate(zip(ORDER, OUTCOMES[case], strict=True), 1):
            clock.set_utc(start + timedelta(days=day))
            uid = f"trial20-{day}"
            for n in range(5):
                await _stimulus(core, f"{uid}-warm-{n}", "w", 1.0)
            letter = await _meet(core, uid, "letter")
            measured = letter["valuation"]
            if measured["before"]["loneliness"] or measured["relief"] or measured["cost"] <= 0:
                raise RuntimeError("Expected a costly contact without loneliness relief")
            signal = await core.process(dict(id=uid + "-response", type="lab_observation", text="Отклик.",
                                             experience_of=letter["id"], reaction=REACTIONS[key], intensity=1.0))
            issued = signal["experience"]
            clock.advance(minutes=1)
            target = await _meet(core, uid + "-next", "letter" if match == "1" else "book")
            check = target["experience"]
            if (check["status"] != "checked" or check["prediction"] != issued["prediction"]
                    or check["same"] != (match == "1") or check["samples"] != day):
                raise RuntimeError("Invalid forward check")
            trace.append(dict(step=day, reaction=REACTIONS[key], cost=measured["cost"], value=measured["value"],
                              immediate=issued["immediate"], delta=issued["delta"], prior=issued["rule"],
                              prediction=issued["prediction"], same=check["same"], rule=check["rule"]))
    return dict(case=case, trace=trace)


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        return [await compare(Path(tmp) / f"{case}.db", datetime(2026, 1, 1, 14, tzinfo=UTC), case)
                for case in CASES]
