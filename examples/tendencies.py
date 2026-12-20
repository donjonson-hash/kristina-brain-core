"""Trace one candidate through four situations, an exception and a restart. Scripted SQLite."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, engine
from clarification import observe, send
from value_conflicts import teach

from kristina_brain.reflection import Decision, prepare_decision
from kristina_brain.tendencies import discover_tendencies
from kristina_brain.value_conflicts import Part, Situation

KEEP = "Я хочу и дальше выбирать честность."
DECLINE = "Я не хочу считать честность своей чертой."
WITHDRAW = "Я отменяю своё решение и дальше выбирать честность."
# Time, partner, context, competing value, actual outcome, declared action.
CASES = (
    (1, "marcel", "promise", 3, (0, 1, 0, -1), "Я не уверена, что успею к тебе."),
    (6, "editor", "route", 0, (-1, 1, 0, 0), "В моём отчёте ошибка. Придётся согласовать маршрут заново."),
    (10, "friend", "comfort", 2, (0, 1, 0, 0), "Я пока не знаю, примут ли твою заявку."),
    (15, "marcel", "booking", 3, (0, 1, 0, 0), "Я ещё не забронировала номер."),
    (38, "guide", "delay", 3, (0, -1, 0, 1), "Я сказала, что уже вышла, хотя ещё собиралась."),
)


async def act(brain, n, *, case=None, avoid=False, execute=True, compromise=False, scene=None):
    day, partner, context, rival, observed, text = case or CASES[n - 1]
    minute = day * 1440 + n * 10
    brain.clock.set_utc(START + timedelta(minutes=minute))
    direct = tuple(1 if i == 1 else -1 if i == rival else 0 for i in range(4))
    parts = (Part("direct", direct), Part("avoid", tuple(-x for x in direct)))
    if compromise:
        parts += (Part("both", tuple(abs(x) for x in direct)),)
    situation = Situation(parts, 1)
    plan = ("avoid",) if avoid else ("direct",)
    d = await prepare_decision(brain, "demo", observer_id="writer", partner_id=partner, context_id=context,
                               scene_id=scene or f"scene{n}", delivery_id=f"choice{n}", situation=situation, plan=plan)
    if not await d.is_current(brain, "demo", situation):
        raise AssertionError("expired decision")
    await send(brain, d.delivery_id, text, d.delivery_cues("demo"), minute)
    brain.clock.advance(minutes=3)
    if execute:
        await observe(brain, f"act{n}", "Поступок подтверждён.", d.execution_cues("demo", executed=plan),
                      minute + 1, author=partner, kind="confirmed")
        if observed is not None:
            await observe(brain, f"result{n}", "Стали известны последствия.",
                          d.outcome_cues("demo", effects=observed), minute + 2, author=partner)
    return d


async def read(brain, history):
    return await discover_tendencies(brain, "demo", observer_id="writer", history=tuple(history))


async def say(brain, history, text, key, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    view = await read(brain, history)
    if not await view.is_current(brain, "demo", history=tuple(history)):
        raise AssertionError("stale preview")
    tags = view.delivery_cues("demo", delivery_id=key, text=text)
    if not tags:
        raise AssertionError((view.status, text))
    await send(brain, key, text, tags, minute)


async def replay(path):
    rows = []

    async def record(name):
        view = await read(brain, history)
        if view.status != "ok":
            raise AssertionError((name, view.status))
        rows.append(dict(id=name, **asdict(view), questions=[t.question for t in view.tendencies if t.question]))

    brain = engine(path)
    await brain.start()
    history = []
    try:
        await teach(brain)
        for n in range(1, 5):
            history.append(await act(brain, n))
            await record(f"day{CASES[n-1][0]}")
        await say(brain, history, KEEP, "keep", 15 * 1440 + 60)
        await record("keep")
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
        history = [Decision.model_validate_json(t) for t in receipts]
        await record("restart")
        history.append(await act(brain, 5, avoid=True))
        await record("counter")
        brain.clock.set_utc(START + timedelta(days=130))
        await record("expired")
        await say(brain, history, WITHDRAW, "withdraw", 130 * 1440 + 1)
        await record("withdraw")
    finally:
        await brain.shutdown()

    for name in ("decline", "one_person", "no_cost", "unresolved"):
        brain = engine(path.with_name(name + ".db"))
        await brain.start()
        history = []
        try:
            await teach(brain)
            for n, (day, partner, context, rival, result, text) in enumerate(CASES[:4], 1):
                if name == "one_person":
                    partner = "marcel"
                if name == "no_cost":
                    result = (0, 1, 0, 0)
                if name == "unresolved" and n == 4:
                    result = None
                history.append(await act(brain, n, case=(day, partner, context, rival, result, text)))
            if name == "decline":
                await say(brain, history, DECLINE, "decline", 15 * 1440 + 60)
            await record(name)
        finally:
            await brain.shutdown()
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "views.db")), ensure_ascii=False, indent=2, default=str))
