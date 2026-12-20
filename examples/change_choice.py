"""Three independent histories. All utterances and observed results are scripted."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from self_model import (
    BINARY,
    COMBINE,
    CORRECT,
    DROP,
    MIXED,
    REQUEST,
    START,
    WISH,
    act,
    engine,
    read,
    say,
    seed,
    send,
)

from kristina_brain.change_choice import boundary_cues, preview_change
from kristina_brain.reflection import Decision

CLOSE = "Я не хочу обсуждать, стоит ли звонить первой, когда мы в разных городах."
OPEN = "Я снова готова обсудить, стоит ли звонить первой, когда мы в разных городах."
GOOD = (1, 1, 1, 1)


async def boundary(brain, text, key, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    cues = boundary_cues("demo", **REQUEST, delivery_id=key, text=text)
    await send(brain, key, text, cues, minute)


async def inspect_scene(brain, history, situation=COMBINE, scene="next"):
    return await preview_change(brain, "demo", **REQUEST, history=tuple(history), scene_id=scene, situation=situation)


async def replay(path):
    rows = []

    async def capture(name, situation=COMBINE):
        before = await read(brain, history)
        result = await inspect_scene(brain, history, situation)
        after = await read(brain, history)
        if before != after:
            raise AssertionError("a preview changed the self-model")
        rows.append(dict(id=name, result=asdict(result), model=asdict(after)))

    brain = engine(path)
    await brain.start()
    history = []
    try:
        await seed(brain)
        await say(brain, CORRECT, "portrait", 15)
        for n in range(1, 4):
            history.append(await act(brain, n, False))
            await capture(f"day{n}")
        await capture("busy", BINARY)
        await boundary(brain, CLOSE, "stop", 4360)
        await capture("closed")
        for n in range(32):
            await brain.ingest_message(scope_id="demo", event_id=f"aside{n}", user_input="Продолжаем.")
        await brain.run_sleep_consolidation("demo")
        now = brain.clock.now_utc()
        receipts = [d.model_dump_json() for d in history]
    finally:
        await brain.shutdown()

    brain = engine(path)
    brain.clock.set_utc(now)
    await brain.start()
    try:
        history = [Decision.model_validate_json(t) for t in receipts]
        await capture("restart")
        await boundary(brain, OPEN, "reopen", 4380)
        await capture("open")
        history.append(await act(brain, 4, True, result=MIXED))
        await capture("counterexample")
        await say(brain, WISH, "wish", 5820)
        await capture("wish")
        await say(brain, DROP, "drop", 5821)
        await capture("withdrawn")
    finally:
        await brain.shutdown()

    for name, called, outcome in (("keep", True, GOOD), ("partial", False, (1, 1, None, -1))):
        brain = engine(path.with_name(name + ".db"))
        await brain.start()
        try:
            await seed(brain)
            await say(brain, CORRECT, "portrait", 15)
            history = [await act(brain, n, called, result=outcome) for n in range(1, 4)]
            await capture(name)
        finally:
            await brain.shutdown()
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "change.db")), default=str, ensure_ascii=False, indent=2))
