"""Compare two offline timelines from a single synthetic event, without a night cycle."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, Appraisal, AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.respite import choose_respite, preview_respite

START = datetime(2026, 12, 20, 10, tzinfo=UTC)
PROFILE = replace(DEFAULT_PROFILE, timezone="UTC")
SCOPE = "demo"
MESSAGE = "В учебной симуляции связь с метеостанцией потеряна."


def engine(path: Path, clock: FixedClock) -> BrainEngine:
    return BrainEngine(AsyncSQLiteStateStore(path), profile=replace(PROFILE, daytime_recovery=True), clock=clock)


async def seed(path: Path) -> None:
    brain = engine(path, FixedClock(START))
    await brain.start()
    try:
        result = await brain.ingest_message(
            scope_id=SCOPE,
            event_id="signal-loss",
            user_input=MESSAGE,
            explicit_appraisal=Appraisal(
                reaction="concern",
                intensity=0.90,
                source_quote=MESSAGE,
                interest_action="keep",
                topic="связь",
                reflection="Пока неизвестно, когда восстановится связь.",
            ),
        )
        if not result["event_applied"]:
            raise RuntimeError("The synthetic event was not applied")
    finally:
        await brain.shutdown()


async def timeline(path: Path, *, pause: bool) -> dict[str, dict[str, float | bool]]:
    clock = FixedClock(START)
    brain = engine(path, clock)
    await brain.start()
    try:
        before = await preview_respite(brain, SCOPE)
        if pause:
            chosen = await choose_respite(brain, SCOPE, before, minutes=30)
            if not chosen.active:
                raise RuntimeError("The selected break did not start")
        rows: dict[str, dict[str, float | bool]] = {}
        for minute in (0, 15, 30, 240):
            clock.set_utc(START + timedelta(minutes=minute))
            view = await preview_respite(brain, SCOPE)
            rows[f"+{minute} min"] = {
                "pressure": view.pressure,
                "cognitive": view.cognitive,
                "active": view.active,
                "pressure_change": round(view.pressure - before.pressure, 6),
                "cognitive_change": round(view.cognitive - before.cognitive, 6),
            }
        return rows
    finally:
        await brain.shutdown()


async def main() -> None:
    with TemporaryDirectory() as directory:
        ordinary = Path(directory) / "ordinary.db"
        selected = Path(directory) / "selected.db"
        await seed(ordinary)
        # The store is closed. Both timelines start with the same committed event.
        copyfile(ordinary, selected)
        report = {
            "ordinary": await timeline(ordinary, pause=False),
            "chosen_30_min": await timeline(selected, pause=True),
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
