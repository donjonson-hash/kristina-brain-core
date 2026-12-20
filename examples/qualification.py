"""A local exception, its withdrawal and an independent refusal. Scripted SQLite only."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, deliver, engine
from clarification import observe, send
from reflection import COMBINE, MIXED, seed
from self_model import CALL, PAIR

from kristina_brain.qualification import RULE, preview_qualification
from kristina_brain.reflection import Decision, prepare_decision
from kristina_brain.self_model import practice_context

PRACTICE = replace(CALL, condition="когда он просит дать ему время")
REQUEST = dict(**(PAIR | dict(context_id="space")), practice=PRACTICE)
DECISIONS = PAIR | dict(context_id=practice_context("demo", "space", PRACTICE))
QUALIFY = "Когда он просит дать ему время, я могу не звонить первой и сохранить близость."
RETAIN = "Когда он просит дать ему время, я по-прежнему считаю важным звонить первой."
WITHDRAW = "Я отменяю исключение для случаев, когда он просит дать ему время."
GOOD = (1, 1, 0, 1)


async def establish(brain):
    await seed(brain)
    for n, text in enumerate(("Я позвонила брату.", "Я набрала номер сестры."), 11):
        brain.clock.set_utc(START + timedelta(minutes=n))
        await deliver(brain, n, f"{text} Я поняла, что {RULE}.")


async def day(brain, n, called, effects, *, day_id=None, executed=True):
    minute = 1440 * (day_id or n) + 10 * n
    brain.clock.set_utc(START + timedelta(minutes=minute))
    plan = PRACTICE.doing if called else PRACTICE.skipping
    decision = await prepare_decision(
        brain, "demo", **DECISIONS, scene_id=f"day{n}", delivery_id=f"choice{n}",
        situation=COMBINE, plan=plan,
    )
    text = "Я позвоню первой." if called else "Я дам ему время."
    await send(brain, decision.delivery_id, text, decision.delivery_cues("demo"), minute)
    brain.clock.advance(minutes=3)
    if executed:
        await observe(brain, f"act{n}", "Действие подтверждено.", decision.execution_cues("demo", executed=plan),
                      minute + 1, author="marcel", kind="confirmed")
        if effects is not None:
            await observe(brain, f"result{n}", "Стало известно, как прошла встреча.",
                          decision.outcome_cues("demo", effects=effects), minute + 2, author="marcel")
    return decision


async def read(brain, history, **changes):
    return await preview_qualification(brain, "demo", **(REQUEST | changes), history=tuple(history))


async def say(brain, history, text, key, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    q = await read(brain, history)
    if not await q.is_current(brain, "demo", **REQUEST, history=tuple(history)):
        raise AssertionError("stale qualification")
    cues = q.delivery_cues("demo", text=text, delivery_id=key)
    if not cues:
        raise AssertionError((q.status, q.signal, q.position))
    await send(brain, key, text, cues, minute)


async def replay(path):
    rows = []
    history = []

    async def capture(name, records=None, **changes):
        view = await read(brain, history if records is None else records, **changes)
        rows.append(dict(id=name, **asdict(view), position=view.position, local_rule=view.local_rule))

    brain = engine(path)
    await brain.start()
    try:
        await establish(brain)
        await capture("origin")
        for n, called in enumerate((True, False, True, False), 1):
            history.append(await day(brain, n, called, MIXED if called else GOOD))
            await capture(f"day{n}")
        await say(brain, history, QUALIFY, "exception", 5810)
        await capture("qualified")
        await capture("another_person", [], partner_id="friend")
        await capture("another_context", [], context_id="ordinary",
                      practice=replace(PRACTICE, condition="когда мы в разных городах"))
        for n in range(32):
            await brain.ingest_message(scope_id="demo", event_id=f"aside{n}", user_input="Продолжаем.")
        await brain.run_sleep_consolidation("demo")
        receipts = [d.model_dump_json() for d in history]
    finally:
        await brain.shutdown()
    brain = engine(path)
    brain.clock.set_utc(START + timedelta(days=36))
    await brain.start()
    try:
        history = [Decision.model_validate_json(r) for r in receipts]
        await capture("restart")
        await say(brain, history, WITHDRAW, "withdraw", 36 * 1440 + 1)
        await capture("withdrawn")
    finally:
        await brain.shutdown()
    for name, effects in (("retained", (MIXED, GOOD, MIXED, GOOD)), ("mixed", (MIXED, GOOD, GOOD, GOOD)),
                          ("support", (GOOD, MIXED, GOOD, MIXED))):
        brain = engine(path.with_name(name + ".db"))
        await brain.start()
        try:
            await establish(brain)
            history = [await day(brain, n, n % 2 == 1, result) for n, result in enumerate(effects, 1)]
            if name == "retained":
                await say(brain, history, RETAIN, "retain", 5810)
            await capture(name)
        finally:
            await brain.shutdown()
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "case.db")), indent=2, ensure_ascii=False))
