"""Local opt-in profiles. Stage 33 keeps its own anonymous database."""
from __future__ import annotations

import json
import math
import os
import sqlite3
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from ..clock import ClockProvider, SystemClock
from . import face34
from .camera33 import Box
from .continuity342 import Continuity
from .live import owner
from .mock import Sample
from .pose3421 import Pose
from .vision33 import GAP, SCHEMA, Row, Vision

Vector = list[float]
SAMPLES = face34.VIEW_SIZE


def label(value: str) -> str:
    value = unicodedata.normalize("NFC", value.strip())
    if not 1 <= len(value) <= 40 or not all(c.isalnum() or c in " -_." for c in value) or not any(
        c.isalnum() for c in value
    ):
        raise ValueError("Нужно имя или псевдоним длиной до 40 символов.")
    return value


@contextmanager
def storage(path: Path) -> Iterator[sqlite3.Connection]:
    """Only stage 34 owns this database. Never adopt an existing anonymous journal."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink():
        raise ValueError("Для профилей нужен отдельный локальный файл.")
    with owner(path):
        if not path.exists():
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not tables:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("""CREATE TABLE people(
                        id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL, key TEXT NOT NULL UNIQUE,
                        version TEXT NOT NULL, vectors TEXT NOT NULL)""")
                    db.execute(SCHEMA)
                    db.execute("""ALTER TABLE encounters ADD COLUMN person TEXT NOT NULL
                        REFERENCES people(id) ON DELETE CASCADE""")
                    db.execute("CREATE INDEX personal_history ON encounters(person,id)")
                    db.execute("PRAGMA user_version=34")
            elif tables != {"encounters", "people"} or db.execute("PRAGMA user_version").fetchone()[0] != 34:
                raise ValueError("Нужен отдельный журнал этапа 34.")
            db.execute("PRAGMA secure_delete=ON")
            yield db


def profiles(db: sqlite3.Connection) -> dict[str, list[Vector]]:
    result = {}
    for row in db.execute("SELECT id,version,vectors FROM people"):
        if row["version"] != face34.VERSION:
            raise ValueError("Профиль записан другим алгоритмом. Нужна повторная регистрация.")
        samples = json.loads(row["vectors"])
        if (not isinstance(samples, list) or len(samples) not in
                range(SAMPLES, face34.MAX_VIEWS * SAMPLES + 1, SAMPLES)):
            raise ValueError("Повреждена группа образцов профиля.")
        result[row["id"]] = samples
    return result


def register(db: sqlite3.Connection, name: str, samples: list[Vector]) -> str:
    name = label(name)
    if db.execute("SELECT 1 FROM people WHERE key=?", (name.casefold(),)).fetchone():
        raise ValueError("Имя уже зарегистрировано. Существующая память сохранена.")
    if len(samples) != SAMPLES or any(len(v) != face34.DIM or not all(math.isfinite(x) for x in v)
                                     for v in samples):
        raise ValueError("Недостаточно качественных образцов.")
    if any(not face34.similar(v, u) for i, v in enumerate(samples) for u in samples[:i]):
        raise ValueError("Нужна однородная серия с одним лицом.")
    existing = profiles(db)
    for group in existing.values():
        if any(face34.similar(v, u) for v in samples for u in group):
            raise ValueError("Есть похожий профиль. Дублирование памяти отменено.")
    uid = uuid4().hex
    candidates = {**existing, uid: samples}
    if any(face34.identify(v, candidates) != key for key, group in candidates.items() for v in group):
        raise ValueError("Профили недостаточно различимы. Новые образцы не сохранены.")
    with db:
        db.execute("INSERT INTO people VALUES (?,?,?,?,?)",
                   (uid, name, name.casefold(), face34.VERSION, json.dumps(samples, allow_nan=False)))
    return uid


def forget(db: sqlite3.Connection, name: str) -> None:
    with db:
        if not db.execute("DELETE FROM people WHERE key=?", (label(name).casefold(),)).rowcount:
            raise ValueError("Профиль не найден.")


@contextmanager
def session(db: sqlite3.Connection, device: int, *, signal: Callable[[str], str],
            clock: ClockProvider | None = None, world: Path | None = None) -> Iterator[PersonalVision]:
    visitor = PersonalVision(db, device, clock or SystemClock(), world, signal)
    try:
        yield visitor
    finally:
        visitor.interrupt()


class PersonalVision(Vision):
    """Require stable attribution before reading history. Never transfer an open encounter."""

    def __init__(self, db: sqlite3.Connection, device: int, clock: ClockProvider,
                 world: Path | None, signal: Callable[[str], str]):
        self.continuity = Continuity()
        super().__init__(db, device, clock, world, signal)
        self.names = {r["id"]: r["name"] for r in db.execute("SELECT id,name FROM people")}

    def interrupt(self) -> None:
        self.continuity.end("interrupted", self.last)
        super().interrupt()

    def _visible_at_check(self, t: float, stable: bool) -> bool:
        # Only reached on an actual match for the still-active profile.
        if stable:
            return True
        if self.continuity.supported(t):
            self.continuity.stats["assisted_checks"] += 1
            return True
        return False

    def feed(self, sample: Sample, t: float, who: str | None = None, *,
             reason: str | None = None, box: Box | None = None,
             near_current: bool = False, pose: Pose | None = None) -> list[Row]:
        if not math.isfinite(t) or (self.last is not None and t <= self.last):
            raise ValueError("Время наблюдения должно возрастать.")
        if sample.quality != "single" or who not in self.names:
            who = None
        events: list[Row] = []
        if self.active is not None and who is not None and self.person != who:
            self.continuity.end("profile_change", t)
            events.append(dict(event="change", id=self.active))
            self.interrupt()
        if self.active is not None:
            self.continuity.update(t, sample.quality, who is not None, reason, box,
                                   near_current=near_current, pose=pose)
        if self.active is None and self.person != who:
            self.candidate = ""
            self.person = who
        if sample.quality == "single" and who is None:
            # No identity evidence. Never reuse the last match, attribute an exit,
            # or treat a blurred face as several people. Keep the original deadline.
            gap = self.last is not None and t - self.last > GAP
            self.last = t
            self.candidate, self.count = "", 0
            self._multiple.append(False)
            if self.due is not None and (gap or t >= self.due):
                events.append(self._observe("unknown"))
            return events
        for event in super().feed(sample, t):
            if event["event"] == "arrival":
                event["name"] = self.names[self.person]
                self.continuity.update(t, sample.quality, True, reason, box, pose=pose)
            elif event["event"] == "exit":
                self.continuity.end("exit", t)
            events.append(event)
        return events
