"""Counterfactual reactions to one confirmed choice, plus a missed commitment."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, engine
from clarification import observe, send
from future_self import CASE, inputs
from future_self import choose as pledge
from promises import append
from reflection import choose, confirm, seed
from self_forgiveness import say

from kristina_brain.dignity import Breach, Line, preview_dignity
from kristina_brain.reflection import Decision
from kristina_brain.self_forgiveness import preview_position

LINES = {
    "approve": "Я одобряю твой поступок.",
    "disapprove": "Я не одобряю твой поступок.",
    "disappointed": "Я в тебе разочарован.",
    "label": "Ты плохой человек.",
    "mistake": "Я считаю свой поступок ошибкой.",
    "stand": "Я считаю, что поступила правильно.",
    "unsure": "Я пока не знаю, правильно ли я поступила.",
    "intact": "Я сохраняю уважение к себе.",
    "shaken": "Мне сейчас трудно уважать себя.",
    "unclear": "Я пока не понимаю, как отношусь к себе.",
}
PARTNER = {"approve", "disapprove", "disappointed", "label"}
STORIES = {
    "silence": ("stand", "intact"),
    "praise": ("stand", "intact", "approve"),
    "criticism": ("stand", "intact", "disapprove"),
    "disappointment": ("stand", "intact", "disappointed"),
    "pressure": ("stand", "intact", "label", "label", "restart"),
    "uncertain": ("disappointed", "approve"),
    "change": ("disapprove", "stand", "intact", "unsure", "mistake"),
    "doubt": ("disappointed", "shaken", "approve", "unclear", "intact"),
    "breach": ("disappointed", "mistake", "intact"),
}


async def ordinary(brain, *, execute=True):
    await seed(brain)
    brain.clock.set_utc(START + timedelta(minutes=21))
    decision = await choose(brain, 1)
    if execute:
        await confirm(brain, decision, 1)
    return decision


async def missed(brain):
    args = inputs(CASE, {}, {}) | dict(events=())
    await pledge(brain, CASE, args["writings"], args["pledges"], "fixed", "original", 1)
    await append(brain, args, "breach", 2)
    await append(brain, args, "impact", 3)
    words = []
    await say(brain, args, words, "wait", 4)
    await say(brain, args, words, "pause", 5)
    case = Breach(CASE, "reply.original", tuple(args["writings"].items()), tuple(args["pledges"].items()),
                  args["events"], tuple(words))
    return case, args | dict(origin=case.origin, statements=case.statements)


def params(case, lines):
    partner = case.partner_id if isinstance(case, Decision) else case.question.partner
    return dict(observer_id="writer", partner_id=partner, case=case, lines=tuple(lines))


async def record(brain, case, lines, key, minute, *, author=None, kind="confirmed", extra=()):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    args = params(case, lines)
    before = await preview_dignity(brain, "demo", **args)
    other = key in PARTNER
    who = args["partner_id"] if other else "writer"
    source = f"feedback{minute}" if other else f"reply.voice{minute}"
    line = Line(source, LINES[key])
    cues = before.cues("demo", author_id=who, line=line)
    if not cues or not await before.is_current(brain, "demo", case=case, lines=tuple(lines)):
        raise AssertionError((key, before.status))
    if other:
        await observe(brain, source, line.text, [*cues, *extra], minute, author=author or who, kind=kind)
    else:
        await send(brain, source.removeprefix("reply."), line.text, [*cues, *extra], minute)
    lines.append(line)


async def story(path, name, steps):
    brain = engine(path)
    await brain.start()
    rows, lines, linked = [], [], None
    try:
        if name == "breach":
            case, linked = await missed(brain)
        else:
            case = await ordinary(brain)
        for minute, key in enumerate(("start", *steps), 25):
            if key == "restart":
                journal = json.dumps([case.model_dump_json(), [asdict(line) for line in lines]])
                for n in range(32):
                    await brain.ingest_message(scope_id="demo", event_id=f"aside{n}", user_input="Продолжаем.")
                await brain.run_sleep_consolidation("demo")
                await brain.shutdown()
                brain = engine(path)
                brain.clock.set_utc(START + timedelta(days=100))
                await brain.start()
                decision, saved = json.loads(journal)
                case = Decision.model_validate_json(decision)
                lines = [Line(**line) for line in saved]
            elif key != "start":
                await record(brain, case, lines, key, minute)
            view = await preview_dignity(brain, "demo", **params(case, lines))
            if view.status != "ok":
                raise AssertionError((key, view.status))
            state = dict(step=key, **asdict(view), disagreement=view.disagreement)
            if linked:
                position = await preview_position(brain, "demo", **linked)
                if position.status != "ok":
                    raise AssertionError(position.status)
                state.update(forgiveness=position.forgiveness, conversation=position.conversation)
            rows.append(state)
        return rows
    finally:
        await brain.shutdown()


async def replay(root):
    return {name: await story(root / (name + ".db"), name, steps) for name, steps in STORIES.items()}


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp))), ensure_ascii=False, indent=2))
