"""One partner across two conditions, a temporary exception and a change of pattern."""
from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from choice import START, engine
from clarification import answer, ask, observe, seed, send, trigger
from consequences import LINES, PAIR, PLAN

from kristina_brain import BrainEngine
from kristina_brain.clarification import preview_clarification, response_cues
from kristina_brain.consequences import consequence_cues
from kristina_brain.forecast_review import prepare_forecast
from kristina_brain.support_history import preview_support_history

DISCUSS = "Давай вместе разберём, кому лучше позвонить."
LISTEN = "Просто выслушай меня."
SPACE = "Решение я хочу принять сам."
STOP = "Я не хочу сейчас это обсуждать."
TIMELINE = (
    ("ordinary", DISCUSS), ("urgent", SPACE), ("ordinary", DISCUSS),
    ("urgent", SPACE), ("ordinary", DISCUSS), ("urgent", SPACE),
    ("ordinary", LISTEN), ("ordinary", LISTEN), ("ordinary", LISTEN), ("ordinary", STOP),
)


async def direct(
    brain: BrainEngine, index: int, text: str, condition: str = "ordinary", *,
    scene: str | None = None, day: int | None = None,
) -> str:
    minute = (index if day is None else day) * 1440 + 60 + 2 * index
    brain.clock.set_utc(START + timedelta(minutes=minute + 1))
    identity = PAIR | dict(scene_id=scene or f"episode{index}", delivery_id=f"turn{index}")
    ticket = await prepare_forecast(
        brain, "demo", **identity, action=PLAN, selected_index=2, condition_id=condition,
    )
    if ticket is None:
        raise RuntimeError("missing forecast")
    await send(brain, identity["delivery_id"], LINES[ticket.strategy], list(ticket.cues), minute)
    cues = consequence_cues("demo", **PAIR, delivery_id=identity["delivery_id"], label="position")
    cues.extend(response_cues("demo", **identity, text=text))
    await observe(brain, f"partner{index}", text, cues, minute + 1)
    return (await preview_clarification(brain, "demo", **identity)).next_step


async def replay(path: Path) -> list[dict[str, Any]]:
    brain = engine(path)
    await brain.start()
    report = []
    try:
        await seed(brain, 9)
        for i, (condition, text) in enumerate(TIMELINE):
            if i == 0:
                brain.clock.set_utc(START + timedelta(minutes=43))
                await ask(brain, await trigger(brain))
                step = (await answer(brain, text)).next_step
            else:
                step = await direct(brain, i, text, condition)
            if i == 5:
                now = brain.clock.now_utc()
                await brain.run_sleep_consolidation("demo")
                await brain.shutdown()
                brain = engine(path)
                brain.clock.set_utc(now)
                await brain.start()
            row: dict[str, Any] = dict(day=i + 1, condition=condition, text=text, step=step)
            for key in ("ordinary", "urgent"):
                view = await preview_support_history(brain, "demo", **PAIR, condition_id=key)
                if view.status != "ok":
                    raise AssertionError(view.status)
                row[key] = dict(current=view.current, recurring=view.recurring,
                                evidence=[item.reading for item in view.evidence],
                                sources=[item.sources for item in view.evidence], reset=view.reset_sources)
            report.append(row)
    finally:
        await brain.shutdown()
    return report


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "history.db")), ensure_ascii=False, indent=2))
