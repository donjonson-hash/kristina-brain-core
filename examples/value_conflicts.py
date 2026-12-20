"""Counterfactual histories for an isolated writer. No live messages or model calls."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import deliver, engine

from kristina_brain.value_conflicts import (
    CLAIMS,
    Part,
    Situation,
    preview_value_conflict,
    priority_claim,
)

IDENTITY = dict(observer_id="writer", scene_id="tickets")
EXPERIENCES = (
    ("Я выбрала другой маршрут.", "Я назначила время отъезда."),
    ("Я вернула соседу кошелёк.", "Я рассказала подруге правду."),
    ("Я помогла сестре найти врача.", "Я нашла брату жильё."),
    ("Я встретила брата на вокзале.", "Я позвонила подруге вечером."),
)
SELF = priority_claim("autonomy", "closeness")
BOND = priority_claim("closeness", "autonomy")
FLY = Part("fly", (-1, 1, 0, 1))
STAY = Part("stay", (1, 1, 0, 0))
CALL = Part("call", (0, 0, 1, 1), attach_to=("stay",))
BINARY = Situation((FLY, STAY, CALL), 1)
COMBINE = Situation(BINARY.parts, 2)


async def teach(brain):
    for i, (claim, experiences) in enumerate(zip(CLAIMS, EXPERIENCES, strict=True)):
        for j, event in enumerate(experiences, 1):
            await deliver(brain, 2*i+j, f"{event} Я поняла, что {claim}.")


async def preview(brain, situation=BINARY):
    return await preview_value_conflict(brain, "demo", **IDENTITY, situation=situation)


async def replay(path):
    brain = engine(path)
    await brain.start()
    rows = []

    async def record(key, situation=BINARY):
        view = await preview(brain, situation)
        if view.result.status == "ok" and not await view.is_current(brain, "demo", **IDENTITY, situation=situation):
            raise AssertionError(key)
        rows.append(dict(
            id=key, **asdict(view.result), recommended=view.result.recommended,
            evidence=[dict(value=b.higher, over=b.lower, sources=[g.statement.source_id for g in b.grounds])
                      for b in view.basis],
        ))

    try:
        await record("empty")
        await teach(brain)
        await record("open")
        await record("combine", COMBINE)
        await record("with_cost", Situation((FLY, STAY, Part("call", (0, -1, 1, 1), 1, ("stay",))), 2))
        await record("unknown", Situation((Part("fly", (1, None, 0, 1)), STAY), 1))
        await record("fruitful_trip", Situation((Part("fly", (1, 1, 0, 1)), STAY), 1))
        await deliver(brain, 9, f"Я купила обратный билет. Я поняла, что {SELF}.")
        await record("one_report")
        await deliver(brain, 10, f"Я перенесла встречу. Я поняла, что {SELF}.")
        await record("autonomy")
        await brain.run_sleep_consolidation("demo")
    finally:
        await brain.shutdown()
    brain = engine(path)
    await brain.start()
    try:
        await record("restart")
        await deliver(brain, 11, f"Я продлила поездку. Я поняла, что {BOND}.")
        await deliver(brain, 12, f"Я осталась с подругой. Я поняла, что {BOND}.")
        await record("cycle")
        await deliver(brain, 13, f"Я отказываюсь от убеждения, что {SELF}.")
        await record("closeness")
        await deliver(brain, 14, f"Я отказываюсь от убеждения, что {BOND}.")
        await record("withdrawn")
        await deliver(brain, 15, f"Я отказываюсь от убеждения, что {CLAIMS[2]}.")
        await record("lost_value", COMBINE)
    finally:
        await brain.shutdown()
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "values.db")), ensure_ascii=False, indent=2))
