"""Anonymous visual encounters. The scheduler remains the sole writer of world.db."""
from __future__ import annotations

import json
import math
import sqlite3
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ..clock import ClockProvider, SystemClock
from ..emotions import AsyncEmotionalCore
from . import PROFILE, reliability
from .live import owner
from .mock import Sample

Row = dict[str, Any]
ENTER, EXIT, FOLLOW, GAP, COOLDOWN = 0.6, 3.0, 4.0, 1.0, 60.0
GREETING = "Кристина · Здравствуй!"
SCHEMA = """CREATE TABLE encounters(
 id INTEGER PRIMARY KEY, device INTEGER NOT NULL, started TEXT NOT NULL,
 region TEXT NOT NULL, context TEXT NOT NULL, decision TEXT NOT NULL, reason TEXT NOT NULL,
 receipt TEXT NOT NULL, outcome TEXT, observed TEXT, ended TEXT, closure TEXT)"""


def context(world: Path | None, clock: ClockProvider) -> Row:
    """Read one consistent snapshot. Never import a sighting as an incoming message."""
    raw, zone = None, "Asia/Colombo"
    if world is not None:
        with closing(sqlite3.connect(world.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.2)) as db:
            db.execute("BEGIN")
            identity = db.execute("SELECT scope FROM autonomous_world WHERE version=1").fetchone()
            if not identity or not identity[0].startswith("lab:mock:"):
                raise ValueError("Нужна база Brain Core Autonomous.")
            scope = identity[0]
            runtime = db.execute("SELECT data FROM autonomous_runtime WHERE id=1").fetchone()
            if runtime:
                zone = json.loads(runtime[0]).get("timezone", zone)
            row = db.execute("SELECT payload FROM brain_emotional_state WHERE scope_id=?", (scope,)).fetchone()
            if row:
                raw = json.loads(row[0])
    state = raw["state"] if raw and "state" in raw else AsyncEmotionalCore.baseline_for(PROFILE)
    if not isinstance(state, dict) or not {"energy", "curiosity", "anxiety"} <= state.keys():
        raise ValueError("Неполный снимок состояния.")
    values = {key: float(state[key]) for key in ("energy", "curiosity", "anxiety")}
    if not all(0 <= value <= 1 for value in values.values()):
        raise ValueError("Некорректный снимок состояния.")
    night = PROFILE.is_night_at(clock.now_utc().astimezone(ZoneInfo(zone)).hour)
    return dict(source="snapshot" if raw and "state" in raw else "baseline", timezone=zone, night=night, **values)


def choose(state: Row, prior: Row, elapsed: float | None) -> tuple[str, str]:
    if state["night"]:
        return "quiet", "night"
    if elapsed is not None and elapsed < COOLDOWN:
        return "quiet", "cooldown"
    if state["energy"] < .35 or state["anxiety"] >= .7 or state["curiosity"] < .35:
        return "quiet", "reserve"
    if prior["effective"] < .4:
        return "quiet", "brief_scenes"
    return "greet", "ready"


@contextmanager
def journal(path: Path, device: int, *, clock: ClockProvider | None = None,
            world: Path | None = None, signal: Callable[[str], str]) -> Iterator[Vision]:
    if world is not None and path.resolve() == world.resolve():
        raise ValueError("Для зрения нужна отдельная база.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with owner(path), closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        if not tables:
            db.execute(SCHEMA)
        elif tables != ["encounters"]:
            raise ValueError("Выберите отдельную базу зрительных встреч.")
        session = Vision(db, device, clock or SystemClock(), world, signal)
        try:
            yield session
        finally:
            session.interrupt()


class Vision:
    # Anonymous mode always leaves this unset. The separate stage 34 schema
    # requires a foreign key on every encounter and never accepts a NULL profile.
    person: str | None = None

    def __init__(self, db: sqlite3.Connection, device: int, clock: ClockProvider,
                 world: Path | None, signal: Callable[[str], str]):
        self.db, self.device, self.clock, self.world, self.signal = db, device, clock, world, signal
        self.active: int | None = None
        self.due: float | None = None
        self.last: float | None = None
        self.candidate, self.since, self.count = "", 0., 0
        self._multiple: deque[bool] = deque(maxlen=5)
        # A restart with an open scene is not another arrival. Wait for a clear interval.
        self.blocked = False
        last = db.execute("SELECT * FROM encounters WHERE device=? ORDER BY id DESC LIMIT 1", (device,)).fetchone()
        if last and last["closure"] != "not_detected":
            self.blocked = True
            if not last["closure"]:
                self.active = last["id"]
                self.interrupt()

    def interrupt(self) -> None:
        if self.active is not None:
            now = self.clock.now_utc().isoformat()
            with self.db:
                self.db.execute("""UPDATE encounters SET ended=?,closure='interrupted',
                    outcome=coalesce(outcome,'unknown'),observed=coalesce(observed,?) WHERE id=?""",
                    (now, now, self.active))
            self.active, self.due, self.blocked = None, None, True

    def _enter(self, sample: Sample, t: float) -> Row:
        now = self.clock.now_utc()
        prior = reliability.estimate(0, 0)
        count, last_signal = 0, None
        if self.person is None:
            history = self.db.execute("SELECT * FROM encounters WHERE device=? ORDER BY id", (self.device,))
        else:
            history = self.db.execute("SELECT * FROM encounters WHERE person=? ORDER BY id", (self.person,))
        for row in history:
            count += 1
            if row["receipt"] in ("printed", "pending", "simulated"):
                last_signal = datetime.fromisoformat(row["started"])
            if row["outcome"] in ("visible", "not_detected"):
                prior = reliability.updated(prior, row["outcome"] == "visible")
        state = context(self.world, self.clock)
        elapsed = (now - last_signal).total_seconds() if last_signal else None
        action, reason = choose(state, prior, elapsed)
        evidence = dict(previous=count, prior=prior, state=state, since_signal=elapsed)
        receipt = "pending" if action == "greet" else "silent"
        assert sample.region is not None
        # Claim before output. A crash after a terminal write must never replay that write.
        fields = "device,started,region,context,decision,reason,receipt"
        args = [self.device, now.isoformat(), sample.region.value, json.dumps(evidence), action, reason, receipt]
        if self.person is not None:
            fields += ",person"
            args.append(self.person)
        with self.db:
            placeholders = ",".join("?" for _ in args)
            self.active = self.db.execute(
                f"INSERT INTO encounters ({fields}) VALUES({placeholders})", args,
            ).lastrowid
        if action == "greet":
            receipt = self.signal(GREETING)
            if receipt not in ("printed", "simulated"):
                raise RuntimeError("Неизвестный результат вывода.")
            with self.db:
                self.db.execute("UPDATE encounters SET receipt=? WHERE id=?", (receipt, self.active))
        self.due = t + FOLLOW
        return dict(event="arrival", id=self.active, decision=action, reason=reason, receipt=receipt, **evidence)

    def _observe(self, outcome: str) -> Row:
        with self.db:
            self.db.execute("UPDATE encounters SET outcome=?,observed=? WHERE id=? AND outcome IS NULL",
                            (outcome, self.clock.now_utc().isoformat(), self.active))
        self.due = None
        return dict(event="followup", id=self.active, outcome=outcome)

    @property
    def repeated_multiple(self) -> bool:
        return sum(self._multiple) >= 3

    def _visible_at_check(self, t: float, stable: bool) -> bool:
        return stable

    def feed(self, sample: Sample, t: float) -> list[Row]:
        """t is monotonic capture time. A poor frame or scheduling gap breaks evidence."""
        if not math.isfinite(t) or (self.last is not None and t <= self.last):
            raise ValueError("Время наблюдения должно возрастать.")
        gap = self.last is not None and t - self.last > GAP
        self.last = t
        q = sample.quality
        uncertain = q not in ("single", "no_detection")
        events: list[Row] = []
        if gap or q in ("unknown", "unavailable"):
            self._multiple.clear()
        self._multiple.append(q == "ambiguous")
        if gap or uncertain:
            self.candidate = ""
            # A stray extra box cannot create an arrival, exit, or positive outcome.
            # Reacquire a stable face before the original deadline. Never extend it.
            if self.due is not None and (
                gap or q != "ambiguous" or self.repeated_multiple or t >= self.due
            ):
                events.append(self._observe("unknown"))
            if uncertain:
                return events
        if q != self.candidate:
            self.candidate, self.since, self.count = q, t, 0
        self.count += 1
        stable = self.count >= 3 and t - self.since + 1e-9 >= (ENTER if q == "single" else EXIT)
        if stable:
            self._multiple.clear()
        if q == "single" and stable and not self.blocked and self.active is None:
            events.append(self._enter(sample, t))
        if self.due is not None:
            if q == "no_detection" and stable:
                events.append(self._observe("not_detected"))
            elif t >= self.due:
                events.append(self._observe("visible" if q == "single" and self._visible_at_check(t, stable) else "unknown"))
        if q == "no_detection" and stable:
            self.blocked = False
            if self.active is not None:
                with self.db:
                    self.db.execute("UPDATE encounters SET ended=?,closure='not_detected' WHERE id=?",
                                    (self.clock.now_utc().isoformat(), self.active))
                events.append(dict(event="exit", id=self.active))
                self.active = None
        return events
