"""Scripted alternatives for a single incident. No live agent or outgoing messages."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, engine
from clarification import observe, send
from future_self import CASE, choose, inputs
from promises import append

from kristina_brain.future_self import Pledge, Term, preview_future
from kristina_brain.promises import Event
from kristina_brain.self_forgiveness import Statement, preview_position

LINES = {
    "regret": "Я сожалею об этом поступке.",
    "accept": "Я принимаю эту часть своего прошлого.",
    "wait": "Я пока не готова себя простить.",
    "forgive": "Я прощаю себя за этот поступок.",
    "uncertain": "Я снова не знаю, простила ли я себя.",
    "pause": "Я не хочу сейчас об этом говорить.",
    "return": "Я хочу вернуться к этому разговору.",
}
REPAIR = ("acknowledge", "remedy", "repaired")
CASES = {
    "unsaid": (*REPAIR, "other"),
    "waiting": ("regret", "accept", "wait", *REPAIR, "other", "pause", "restart"),
    "early": ("forgive", "acknowledge", "remedy", "repaired"),
    "space": ("pause", "forgive", "return", "partner_pause", "later"),
    "revisit": ("regret", "forgive", "uncertain", "pause", "return", "accept"),
}


async def say(brain, args, words, key, minute, origin="reply.original"):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    params = args | dict(origin=origin, statements=tuple(words))
    before = await preview_position(brain, "demo", **params)
    line = Statement(f"line{minute}", LINES[key])
    cues = before.delivery_cues("demo", "writer", line)
    if not cues or not await before.is_current(brain, "demo", **params):
        raise AssertionError((key, before.status))
    await send(brain, line.delivery_id, line.text, cues, minute)
    words.append(line)


async def story(path, steps):
    brain = engine(path)
    await brain.start()
    args = inputs(CASE, {}, {}) | dict(events=())
    words, rows = [], []
    try:
        await choose(brain, CASE, args["writings"], args["pledges"], "fixed", "original", 1)
        for n, key in enumerate(("breach", "impact", *steps), 2):
            if key in LINES:
                await say(brain, args, words, key, n)
            elif key == "partner_pause":
                brain.clock.set_utc(START + timedelta(minutes=n))
                await brain.ingest_message(scope_id="demo", event_id="request", user_input="Давай завтра.")
                # The host records the agreed interval on its delivered reply.
                reply = await brain.record_assistant_reply(
                    scope_id="demo", reply_id="space", reply_text="Хорошо, до завтра.", pause_hours=24,
                )
                if not reply["accepted"]:
                    raise AssertionError(reply)
            elif key == "later":
                brain.clock.advance(minutes=1441)
            elif key == "other":
                brain.clock.set_utc(START + timedelta(minutes=n))
                await observe(brain, "other", "Я тебя прощаю.", [], n, author="friend", kind="confirmed")
            elif key == "restart":
                for i in range(32):
                    await brain.ingest_message(scope_id="demo", event_id=f"aside{i}", user_input="Другой разговор.")
                await brain.run_sleep_consolidation("demo")
                journal = json.dumps([args["writings"], asdict(args["pledges"]["original"]),
                                      [asdict(e) for e in args["events"]], [asdict(w) for w in words]])
                await brain.shutdown()
                brain = engine(path)
                brain.clock.set_utc(START + timedelta(days=100))
                await brain.start()
                writings, p, events, lines = json.loads(journal)
                pledge = Pledge(p["partner"], p["topic"], Term(**p["term"]))
                args = inputs(CASE, writings, {"original": pledge}) | dict(events=tuple(Event(**e) for e in events))
                words = [Statement(**w) for w in lines]
            else:
                await append(brain, args, key, n)
            state = await preview_position(brain, "demo", origin="reply.original", statements=tuple(words), **args)
            if state.status != "ok":
                raise AssertionError((key, state.status))
            view = await preview_future(brain, "demo", **args)
            record, = view.records
            rows.append(dict(step=key, position=asdict(state), record=asdict(record), targets=record.targets()))
        return rows
    finally:
        await brain.shutdown()


async def replay(root):
    return {key: await story(root / (key + ".db"), steps) for key, steps in CASES.items()}


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp))), ensure_ascii=False, indent=2))
