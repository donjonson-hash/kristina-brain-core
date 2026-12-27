"""Local heartbeat scheduler. SQLite is authoritative and the HTML file is disposable."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import tempfile
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import AutonomousCore, timing
from .conditions import before_wake
from .outlook import advance_outlook
from .panel import render
from .room import VirtualRoom

Row = dict[str, Any]


@contextlib.contextmanager
def owner(path: Path) -> Iterator[None]:
    """Use an OS lock, released even on an unclean exit. Never unlink the lock inode."""
    import fcntl

    with Path(str(path.resolve()) + ".live.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another scheduler already owns this world") from exc
        yield


def is_active(path: Path) -> bool:
    """The last commit can still say running after a power loss. Check the current OS lock."""
    import fcntl

    try:
        with Path(str(path.resolve()) + ".live.lock").open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def publish(panel: Path, state: Row) -> None:
    if not state["history"]:
        return
    body = render(state)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=panel.parent, delete=False) as out:
        try:
            out.write(body)
            out.close()
            os.replace(out.name, panel)
        finally:
            Path(out.name).unlink(missing_ok=True)


def check_settings(interval: int, zone: str) -> None:
    if type(interval) is not int or not 1 <= interval <= 3600:
        raise ValueError("Choose an interval of 1 to 3600 seconds")
    try:
        ZoneInfo(zone)
    except ZoneInfoNotFoundError as exc:
        raise ValueError("Unknown time zone") from exc


class Scheduler:
    """One worker holding owner(). Clock injection permits accelerated tests."""

    def __init__(self, core: AutonomousCore):
        self.core = core
        self.db = core._db
        self.clock = core._brain.clock

    async def begin(self, interval: int, zone: str) -> None:
        check_settings(interval, zone)
        async with self.db.turn():
            now = self.clock.now_utc().isoformat()
            state = await self.db.runtime() or dict(
                started_at=now,
                ticks=0,
                sessions=0,
                sleeps=0,
                missed=0,
                interruptions=0,
                due=now,
                last_at=None,
                last_sleep=None,
            )
            if state.get("running"):
                state["interruptions"] += 1
            # The previously configured period covers downtime, even if a new period was requested.
            if state.get("interval", interval) != interval and state.get("last_at"):
                prior = timedelta(seconds=state["interval"])
                due = datetime.fromisoformat(state["due"])
                elapsed = self.clock.now_utc() - due
                if elapsed >= timedelta(0):
                    state["missed"] += elapsed // prior
                    state["due"] = now
                else:
                    state["due"] = min(
                        due, datetime.fromisoformat(state["last_at"]) + timedelta(seconds=interval)
                    ).isoformat()
            state.update(
                running=True,
                session_at=now,
                stopped_at=None,
                sessions=state["sessions"] + 1,
                timezone=zone,
                interval=interval,
            )
            self.core._apply_zone(state)
            await self.db.save_runtime(state, new_session=True)

    async def finish(self) -> None:
        async with self.db.turn():
            state = await self.db.runtime()
            state.update(running=False, stopped_at=self.clock.now_utc().isoformat())
            await self.db.save_runtime(state)

    async def step(self) -> Row | None:
        async with self.db.turn():
            state = await self.db.runtime()
            if not state.get("running") or await self.db.stop_requested():
                return None
            now = self.clock.now_utc()
            due = datetime.fromisoformat(state["due"])
            if now < due:
                return None
            period = timedelta(seconds=state["interval"])
            skipped = (now - due) // period
            # No invented observations or sleeps during downtime. Evolve once at the real time.
            record = await self.db.outlook()
            check = await before_wake(self.db, record, now)
            time_check = await timing.before_wake(self.db, record, now, check)
            sample = await self.core._heartbeat(seq=state["ticks"] + 1)
            sample.update(at=now.isoformat(), missed=skipped, session=state["sessions"], seq=state["ticks"] + 1)
            state["missed"] += skipped
            state["ticks"] += 1
            state["last_at"] = sample["at"]
            state["due"] = (due + (skipped + 1) * period).isoformat()
            if sample["sleep"]:
                state["sleeps"] += 1
                state["last_sleep"] = sample["at"]
                state["last_consolidation"] = dict(sample["consolidation"], at=sample["at"])
            await advance_outlook(self.db, state, sample, self.core._brain.profile.night_hours, record, check, time_check)
            await self.db.log_tick(state["ticks"], sample)
            await self.db.save_runtime(state)
            return sample

    async def view(self) -> Row:
        async with self.db.read_snapshot():
            active = (await self.core._brain.goals(self.core._scope))["active"]
            return {
                **await self.db.runtime(),
                **await self.db.totals(),
                "awaiting": active["command"] if active else None,
                "history": await self.db.recent(),
            }


async def serve(
    path: Path,
    panel: Path,
    interval: int,
    zone: str,
    *,
    room: VirtualRoom | None = None,
    limit: int | None = None,
    report: Callable[[Row], None] | None = None,
) -> None:
    check_settings(interval, zone)
    if limit is not None and limit < 1:
        raise ValueError("A finite run needs at least one tick")
    if panel.suffix.lower() != ".html" or path.resolve() == panel.resolve() or panel.is_symlink():
        raise ValueError("Choose a separate HTML panel file")
    if panel.exists():
        with panel.open("rb") as old:
            if b"<title>Brain Core Autonomous " not in old.read(512):
                raise ValueError("Refusing to overwrite an unrelated HTML file")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    panel.parent.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    with owner(path):
        async with AutonomousCore(path, room=room) as core:
            scheduler = Scheduler(core)
            await scheduler.begin(interval, zone)
            count = 0
            signals = []
            try:
                for sig in (signal.SIGTERM, signal.SIGINT):
                    with contextlib.suppress(NotImplementedError, RuntimeError):
                        loop.add_signal_handler(sig, stop.set)
                        signals.append(sig)
                while not stop.is_set():
                    sample = await scheduler.step()
                    if sample:
                        count += 1
                    if sample or not count:
                        state = await scheduler.view()
                        await asyncio.to_thread(publish, panel, state)
                        if report and (count == 1 or (sample and sample["sleep"])):
                            report({"panel": str(panel.absolute()), "runtime": await scheduler.db.runtime()})
                    if limit and count >= limit:
                        break
                    due = datetime.fromisoformat((await scheduler.db.runtime())["due"])
                    while not stop.is_set():
                        if await scheduler.db.stop_requested():
                            return
                        delay = (due - scheduler.clock.now_utc()).total_seconds()
                        if delay <= 0:
                            break
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(stop.wait(), min(delay, 2.0))
            finally:
                for sig in signals:
                    loop.remove_signal_handler(sig)
                await scheduler.finish()
                await asyncio.to_thread(publish, panel, await scheduler.view())
