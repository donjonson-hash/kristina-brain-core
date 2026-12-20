"""A scoped self-portrait across two kinds of statements, 32 messages and a restart."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, engine
from clarification import observe, send
from reflection import BINARY, COMBINE, MIXED, seed

from kristina_brain.reflection import Decision, prepare_decision
from kristina_brain.self_model import (
    Practice,
    practice_context,
    preview_opportunity,
    preview_self_model,
    statement_cues,
)

PAIR = dict(observer_id="writer", partner_id="marcel", context_id="apart")
CALL = Practice(("stay", "call"), ("stay",), "звоню первой", "звонить первой", "когда мы в разных городах")
SAID = "Я обычно звоню первой, когда мы в разных городах."
WISH = "Я хочу научиться звонить первой, когда мы в разных городах."
DROP = "Я отказываюсь от цели звонить первой, когда мы в разных городах."
CORRECT = "Я обычно не звоню первой, когда мы в разных городах."
REQUEST = dict(**PAIR, practice=CALL)
DECISIONS = PAIR | dict(context_id=practice_context("demo", PAIR["context_id"], CALL))


async def say(brain, text, key, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    codes = statement_cues("demo", **REQUEST, delivery_id=key, text=text)
    await send(brain, key, text, codes, minute)


async def act(brain, n, made_call, *, day=None, scene=None, executed=True, result=MIXED):
    minute = (n if day is None else day) * 1440 + 10 * n
    brain.clock.set_utc(START + timedelta(minutes=minute))
    situation = BINARY if made_call is None else COMBINE
    plan = CALL.doing if made_call else CALL.skipping
    d = await prepare_decision(
        brain, "demo", **DECISIONS, scene_id=scene or f"visit{n}", delivery_id=f"plan{n}",
        situation=situation, plan=plan,
    )
    if not await d.is_current(brain, "demo", situation):
        raise AssertionError("expired decision")
    text = "Я останусь и позвоню первой." if made_call else "Я останусь."
    await send(brain, d.delivery_id, text, d.delivery_cues("demo"), minute)
    brain.clock.advance(minutes=3)
    if executed:
        await observe(brain, f"act{n}", "Выбранный план выполнен.", d.execution_cues("demo", executed=plan),
                      minute + 1, author=PAIR["partner_id"], kind="confirmed")
        if result is not None:
            await observe(brain, f"outcome{n}", "Последствия зафиксированы.",
                          d.outcome_cues("demo", effects=result), minute + 2, author=PAIR["partner_id"])
    return d


async def read(brain, history):
    return await preview_self_model(brain, "demo", **REQUEST, history=tuple(history))


async def replay(path):
    brain = engine(path)
    await brain.start()
    history = []
    rows = []

    async def record(key):
        view = await read(brain, history)
        if not await view.is_current(brain, "demo", **REQUEST, history=tuple(history)):
            raise AssertionError((key, view.status))
        rows.append(dict(id=key, **asdict(view)))

    try:
        await seed(brain)
        await say(brain, SAID, "portrait", 15)
        await record("said")
        for n, call in enumerate((None, False, False, False), 1):
            history.append(await act(brain, n, call))
            await record(f"visit{n}")
        await say(brain, CORRECT, "correction", 5900)
        await record("correction")
        await say(brain, WISH, "wish", 5901)
        await record("wish")
        for n in range(32):
            await brain.ingest_message(scope_id="demo", event_id=f"other{n}", user_input="Продолжаем.")
        await brain.run_sleep_consolidation("demo")
        now = brain.clock.now_utc()
        tickets = [d.model_dump_json() for d in history]
    finally:
        await brain.shutdown()
    brain = engine(path)
    brain.clock.set_utc(now)
    await brain.start()
    try:
        history = [Decision.model_validate_json(t) for t in tickets]
        await record("restart")
        for scenario, situation in (("busy", BINARY), ("available", COMBINE)):
            option = await preview_opportunity(
                brain, "demo", **REQUEST, history=tuple(history), scene_id="visit5", situation=situation,
            )
            rows[-1][scenario] = asdict(option)
        for n in (5, 6, 7):
            history.append(await act(brain, n, True))
            await record(f"visit{n}")
        await say(brain, SAID, "updated", 10200)
        await record("updated")
    finally:
        await brain.shutdown()
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "portrait.db")), default=str, ensure_ascii=False, indent=2))
