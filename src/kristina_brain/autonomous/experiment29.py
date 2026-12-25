"""Compare wording, a reported move and an unsupported contradiction on matched histories."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..clock import FixedClock
from . import AutonomousCore
from .experiment24 import _copy
from .experiment27 import prepare
from .experiment28 import next_scene, round_of_choices
from .live import Scheduler
from .room import Document, VirtualRoom

Row = dict[str, Any]
FIRST = "Книга находится на полке."
SAME = "На полке лежит книга."
MOVE = "Книгу переложили в ящик."
TIMELINE = f"{FIRST} {SAME} {MOVE}"
CASES = {
    "timeline": (TIMELINE, None),
    "literal": (f"{FIRST} {FIRST}", None),
    "paraphrase": (f"{FIRST} {SAME}", None),
    "move": (f"{FIRST} {MOVE}", None),
    "conflict": (f"{FIRST} Книга лежит в ящике.", None),
    "return": (f"{TIMELINE} Книгу перенесли на полку.", None),
    "across": (f"{FIRST} {FIRST}", f"{SAME} {MOVE}"),
    "unsupported": ("Книга на полке? Книга не на полке. Если книгу перенесут в ящик, я замечу.", None),
}


def library(case: str) -> VirtualRoom:
    docs = tuple(Document(subject=subject, text=text)
                 for subject, text in zip(("book", "letter"), CASES[case], strict=True) if text)
    return VirtualRoom(room_id="lab27", table=("book", "map"), drawer=("letter",), shelf=(), documents=docs)


async def recall(path: Path, room: VirtualRoom, at: datetime) -> Row:
    async with AutonomousCore(path, clock=FixedClock(at + timedelta(minutes=128)), room=room) as core:
        return await core.semantic_memory()


async def compare(base: Path, start: datetime) -> list[Row]:
    rows = []
    with TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.db"
        _copy(base, shared)
        at = await prepare(shared, start, positive=True)
        for case in CASES:
            path = Path(tmp) / f"{case}.db"
            _copy(shared, path)
            room = library(case)
            first = await round_of_choices(path, at, room)
            memory = await recall(path, room, at)
            row: Row = dict(case=case, first=first, memory=memory)
            if case == "timeline":
                again = await next_scene(path, at)
                row["second"] = await round_of_choices(path, again, room)
                row["recalled"] = await recall(path, room, again)
            rows.append(row)
    return rows


async def experiment() -> list[Row]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.db"
        start = datetime(2026, 1, 1, 14, tzinfo=UTC)
        async with AutonomousCore(base, clock=FixedClock(start)) as core:
            await Scheduler(core).begin(60, "UTC")
        return await compare(base, start)
