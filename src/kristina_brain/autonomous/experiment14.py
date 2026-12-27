"""Isolate the sleep cycle, its cognitive recharge, and the effect of heartbeat cadence."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from ..clock import FixedClock
from . import AutonomousCore
from .anticipation import latest_anticipation
from .experiment09 import contact
from .experiment12 import present
from .experiment13 import PATTERN, _delay, _rest, prepare
from .live import Scheduler

Row = dict[str, Any]
MODES = ("awake", "hold_reserve", "normal")
CADENCE = 30


@contextmanager
def _intervention(core: AutonomousCore, mode: str) -> Iterator[None]:
    """Local to one temporary engine. Keep night, adaptive learning and ordinary recovery intact."""
    if mode == "normal":
        yield
        return
    brain = core._brain
    sleep = brain._maybe_auto_sleep

    async def controlled(scope_id: str, at: datetime, **kwargs: Any) -> Row | None:
        if mode == "awake":
            return None
        hm = brain.homeostasis
        before = (await hm.load_state(scope_id)).energy.v_cognitive
        result = await sleep(scope_id, at, **kwargs)
        if result and result.get("ran"):
            state = await hm.load_state(scope_id)
            state.energy.v_cognitive = before
            await hm.save_state(scope_id, state)
        return result

    with patch.object(brain, "_maybe_auto_sleep", controlled):
        yield


async def _run(core: AutonomousCore, clock: FixedClock, case: str, cadence: str) -> Row:
    loop = Scheduler(core)
    runtime = (await core.status())["runtime"]
    regular = cadence in ("regular", "throughout")
    if regular or not runtime.get("running"):
        await loop.begin(60 * CADENCE if regular else 60, runtime.get("timezone", "UTC"))
    next_tick = clock.now_utc()
    ticks = 0
    cycles: list[Row] = []
    steps = []

    async def beat(encounter: int) -> None:
        nonlocal ticks
        tick = await loop.step()
        if not tick or tick["sent"] or (regular and tick["missed"]):
            raise RuntimeError("Expected one private heartbeat at the programmed time")
        ticks += 1
        if tick["sleep"]:
            cycles.append(dict(encounter=encounter, at=tick["at"], **tick["consolidation"]))

    async def advance(minutes: int, encounter: int) -> None:
        nonlocal next_tick
        until = clock.now_utc() + timedelta(minutes=minutes)
        while regular and next_tick <= until:
            clock.set_utc(next_tick)
            await beat(encounter)
            next_tick += timedelta(minutes=CADENCE)
        clock.set_utc(until)

    first = 1 if cadence == "throughout" else 11
    # Allow eight checks even if the first hypothesis is only formed at encounter 15.
    limit = 23 if first == 1 else 16
    for i, kind in enumerate((PATTERN + "ABBA")[first - 1:limit], first):
        uid = f"exp13-{i}"
        if i > first:
            await advance(_rest(case, kind), i)
            await present(core, uid)
        elif first == 1:
            await present(core, uid)
        await advance(_delay(case, kind), i)
        if cadence == "contact":
            await beat(i)
        turns = 1 if kind == "A" else 3
        if i < 11:
            training = await core.process(contact(uid, turns))
            if training["valuation"]["status"] != "measured":
                raise RuntimeError("Incomplete training contact")
            continue
        night = (await core._brain.emotions.get_emotional_state(core._scope))["is_night"]
        async with core._db.read_snapshot():
            view = await latest_anticipation(core._db, clock.now_utc(), night=night)
        if view.get("review") or "discovery" not in view:
            raise RuntimeError("Missing pre-outcome view")
        observed = await core.process(contact(uid, turns))
        value, review = observed["valuation"], observed["review"]
        if review.get("status") != "compared" or review["actual"] != value["value"]:
            raise RuntimeError("Missing verified result")
        steps.append(dict(encounter=i, at=review["at"], turns=turns, ticks=ticks, cycles=len(cycles),
                          before=value["before"], relief=value["relief"], cost=value["cost"], actual=value["value"],
                          baseline=view["selection"]["expected"], comparison=review.get("discovery_score"),
                          decision=view["current_decision"], discovery=view["discovery"]))
    return dict(cadence=cadence, ticks=ticks, cycles=cycles, steps=steps)


async def _fork(path: Path, at: datetime, case: str, cadence: str, mode: str) -> Row:
    with TemporaryDirectory() as folder:
        copy = Path(folder) / "trial.db"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(copy)) as dst:
            src.backup(dst)
        clock = FixedClock(at)
        async with AutonomousCore(copy, clock=clock) as core:
            with _intervention(core, mode):
                branch = await _run(core, clock, case, cadence)
        return dict(branch, mode=mode)


async def compare(path: Path, start: datetime, case: str) -> Row:
    """Start matched training controls before encounter 1, and transfer trials before outcome 11."""
    if not path.exists():
        async with AutonomousCore(path, clock=FixedClock(start)):
            pass
    training = [await _fork(path, start, case, "throughout", mode) for mode in MODES]
    at, forecast = await prepare(path, start, case)
    rule = next(iter(forecast["periods"].values()))["discovery"]
    branches = [await _fork(path, at, case, "none", "normal")]
    for cadence in ("contact", "regular"):
        branches.extend([await _fork(path, at, case, cadence, mode) for mode in MODES])
    return dict(case=case, initial=rule, branches=branches, training=training)


async def experiment() -> list[Row]:
    with TemporaryDirectory() as folder:
        start = datetime(2026, 12, 26, 9, tzinfo=UTC)
        return [await compare(Path(folder) / f"{case}.db", start, case) for case in ("pause", "rest")]
