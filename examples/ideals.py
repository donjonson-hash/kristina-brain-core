"""Scripted choices, original wording and a future change of mind in isolated SQLite."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, engine
from clarification import observe, send
from tendencies import act, teach

from kristina_brain.ideals import preview_ideal
from kristina_brain.reflection import Decision, prepare_decision
from kristina_brain.value_conflicts import Part, Situation

BOUNDARY = "Я не хочу стать человеком, который боится изменить своё решение."
LIMIT = "Я не обещаю оставаться здесь навсегда."
PROMISE = "Я обещаю позвонить в воскресенье, если будет связь."
ADOPT = "Мой идеал — говорить правду и оставаться рядом, когда её трудно услышать."
REVISE = "Теперь мой идеал — быть рядом по собственному выбору и прямо говорить о переменах."
WITHDRAW = "Я отказываюсь от своего идеала."
DECLINE = "Я не хочу иметь идеал."
ACCEPT = "Я принимаю себя такой, какая я есть."
REOPEN = "Я снова хочу подумать о своём идеале."
OWN = "Я хочу стать писательницей, которая умеет замечать незнакомые города."
SECOND = (6, "friend", "farewell", 3, (0, -1, 0, 1), "Я скрыла, что скоро уеду, чтобы не расстраивать подругу.")
BOTH = Situation((Part("stay", (0, 1, 0, 1)), Part("leave", (0, 1, 0, -1))), 1)


async def read(brain, history, words):
    return await preview_ideal(brain, "demo", observer_id="writer", decisions=tuple(history), writings=words)


async def say(brain, history, words, key, text, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    view = await read(brain, history, words)
    if not await view.is_current(brain, "demo", observer_id="writer", decisions=tuple(history), writings=words):
        raise AssertionError(view.status)
    tags = view.delivery_cues("demo", observer_id="writer", delivery_id=key, text=text)
    if not tags:
        raise AssertionError(key)
    await send(brain, key, text, tags, minute)
    words[key] = text


async def joint(brain, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    d = await prepare_decision(brain, "demo", observer_id="writer", partner_id="friend", context_id="departure",
                               scene_id="station", delivery_id="station", situation=BOTH, plan=("stay",))
    if not await d.is_current(brain, "demo", BOTH):
        raise AssertionError("stale decision")
    await send(brain, "station", "Я уеду завтра. Давай проведём этот вечер вместе.", d.delivery_cues("demo"), minute)
    brain.clock.advance(minutes=2)
    await observe(brain, "act3", "Разговор состоялся.", d.execution_cues("demo", executed=d.plan),
                  minute + 1, author="friend", kind="confirmed")
    return d


async def outcome(brain, d, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    await observe(brain, "result3", "Разговор был откровенным. Мы стали ближе.",
                  d.outcome_cues("demo", effects=(0, 1, 0, 1)), minute, author="friend")


async def replay(path):
    rows, history, words = [], [], {}

    async def record(name):
        view = await read(brain, history, words)
        if view.status != "ok":
            raise AssertionError((name, view.status))
        rows.append(dict(id=name, **asdict(view), suggestions=[d.question for d in view.suggestions]))

    brain = engine(path)
    await brain.start()
    try:
        await teach(brain)
        history.append(await act(brain, 1))
        await record("honesty")
        history.append(await act(brain, 2, case=SECOND, avoid=True))
        await record("possibility")
        for n, (key, text) in enumerate((("boundary", BOUNDARY), ("limit", LIMIT), ("promise", PROMISE),
                                          ("adopt", ADOPT)), 1):
            await say(brain, history, words, key, text, 6 * 1440 + 30 + n)
            await record(key)
        history.append(await joint(brain, 9 * 1440))
        await record("pending")
        await outcome(brain, history[-1], 9 * 1440 + 3)
        await record("achieved")
        await say(brain, history, words, "revise", REVISE, 10 * 1440)
        await record("revise")
        for n in range(32):
            await brain.ingest_message(scope_id="demo", event_id=f"aside{n}", user_input="Продолжаем.")
        await brain.run_sleep_consolidation("demo")
        journal = json.dumps([words, [d.model_dump_json() for d in history]])
    finally:
        await brain.shutdown()
    brain = engine(path)
    brain.clock.set_utc(START + timedelta(days=100))
    await brain.start()
    try:
        words, receipts = json.loads(journal)
        history = [Decision.model_validate_json(t) for t in receipts]
        await record("restart")
        await say(brain, history, words, "withdraw", WITHDRAW, 100 * 1440 + 1)
        await record("withdraw")
    finally:
        await brain.shutdown()

    for name, response in (("decline", DECLINE), ("accept", ACCEPT), ("own", OWN)):
        brain = engine(path.with_name(name + ".db"))
        await brain.start()
        try:
            history, words = [], {}
            if name != "own":
                await teach(brain)
                history = [await act(brain, 1), await act(brain, 2, case=SECOND, avoid=True)]
            await say(brain, history, words, name, response, 9000)
            await record(name)
            if name == "decline":
                await say(brain, history, words, "reopen", REOPEN, 9001)
                await record("reopen")
        finally:
            await brain.shutdown()
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "ideal.db")), ensure_ascii=False, indent=2, default=str))
