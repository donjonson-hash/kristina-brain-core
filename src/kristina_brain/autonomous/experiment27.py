"""Hold current conditions fixed and exchange only the ownership of earlier responses."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment19 import REACTIONS, _stimulus
from .experiment20 import _meet
from .experiment23 import absence
from .experiment24 import _copy
from .live import Scheduler
from .room import VirtualRoom

Row = dict[str, Any]


def environment(*, present: bool = False) -> VirtualRoom:
    return VirtualRoom(room_id="lab27", table=("book", "map"), drawer=("letter",) if present else (), shelf=())


async def prepare(path: Path, start: datetime, *, positive: bool = False, reverse: bool = False, tied: bool = False) -> datetime:
    clock = FixedClock(start)
    async with AutonomousCore(path, clock=clock, room=environment()) as core:
        await core.process(dict(id="early27", type="lab_observation", text="Предмет.", objects=["letter"], place="drawer"))
        clock.advance(hours=4)
        for n in range(12):
            await _stimulus(core, f"initial27-{n}", "n", 0.0)
        a, b = ("book", "token") if positive else ("token", "book")
        subjects = (a, b, b, a, "letter", "letter")
        for day, (obj, reaction) in enumerate(zip(subjects, "cffccc", strict=True), 1):
            clock.set_utc(start + timedelta(days=day))
            uid = f"history27-{day}"
            for n in range(4):
                await _stimulus(core, uid + f"-warm-{n}", "w", 1.0)
            outcome = await _meet(core, uid, obj)
            await core.process(dict(id=uid + "-response", type="lab_observation", text="Отклик.",
                                    experience_of=outcome["id"], reaction=REACTIONS[reaction], intensity=0.85 if obj == a else 1.0))
        clock.set_utc(start + timedelta(days=7))
        for i in range(2):
            await _stimulus(core, f"background27-{i}", "c", 0.65)
        pair = ["compass" if tied else "book", "map"]
        await core.process(dict(id="nearby27", type="lab_observation", text="Два предмета.",
                                objects=pair[::-1] if reverse else pair, place="table"))
        await core.process(dict(id="table23", type="lab_observation", text="Два предмета.",
                                objects=["letter", "token"], place="table"))
        await core.process(absence())
        clock.advance(hours=1)
        scheduler = Scheduler(core)
        for _ in range(14):
            tick = await scheduler.step()
            if not tick or tick["sent"]:
                raise RuntimeError("Expected private search")
            if tick["retry"]["status"] == "pending":
                return clock.now_utc()
            clock.advance(minutes=1)
        raise RuntimeError("Expected an unresolved search")


async def condition(core: AutonomousCore, *, reserve: float | None = None, curiosity: float | None = None) -> None:
    """Intervene only on the temporary copy. No instruction to pick a subject is given."""
    async with core._db.turn():
        if reserve is not None:
            budget = await core._brain.homeostasis.load_state(core._scope)
            budget.energy.v_cognitive = reserve
            await core._brain.homeostasis.save_state(core._scope, budget)
        if curiosity is not None:
            fast = await core._db.load_fast_state(core._scope)
            if not fast:
                raise RuntimeError("Missing mood")
            fast["state"]["curiosity"] = curiosity
            await core._db.save_fast_state_atomic(core._scope, fast)


async def trial(path: Path, at: datetime, case: str) -> Row:
    room = environment(present=True)
    if case == "tie":
        room = room.model_copy(update={"table": ("compass", "map")})
    trace: list[Row] = []
    clock = FixedClock(at + timedelta(minutes=59))
    async with AutonomousCore(path, clock=clock, room=room) as core:
        count = (await core._db.totals())["events"]
        tick = await Scheduler(core).step()
        if not tick or tick["retry"]["status"] != "pending":
            raise RuntimeError("Premature action")
        await condition(core, reserve=0.2 if case == "depleted" else 0.36,
                        curiosity={"curious": 0.97, "tie": 0.97, "three": 0.935}.get(case))
    minutes = list(range(60, 66))
    if case == "late":
        minutes = list(range(360, 365))
    if case == "resume":
        minutes += list(range(121, 127))
    for minute in minutes:
        clock.set_utc(at + timedelta(minutes=minute))
        async with AutonomousCore(path, clock=clock, room=room) as core:
            if case == "revised" and trace and trace[-1]["status"] == "planned":
                await condition(core, curiosity=0.97)
            tick = await Scheduler(core).step()
            if (not tick or tick["sent"] or tick["object_search"]["debited"] or tick["inspection"]["debited"]
                    or tick["retry"]["debited"] or (await core._db.totals())["events"] != count):
                raise RuntimeError("Unexpected input or competing action")
            trace.append(dict(minute=minute, reserve=tick["rails"]["v_cognitive"],
                              mood=tick["emotions"], **tick["competition"]))
    return dict(case=case, trace=trace)


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        for history, cases in (
            ("original", ("original", "curious", "revised", "depleted", "late")),
            ("positive", ("positive", "resume", "three")), ("reverse", ("reverse",)), ("tied", ("tie",)),
        ):
            shared = Path(tmp) / f"shared-{history}.db"
            _copy(base, shared)
            at = await prepare(shared, start, positive=history == "positive", reverse=history == "reverse",
                               tied=history == "tied")
            for case in cases:
                path = Path(tmp) / f"{case}.db"
                _copy(shared, path)
                rows.append(await trial(path, at, case))
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
