"""Eight isolated, scripted outcomes for a theatre commitment. No live messages."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, engine
from clarification import observe, send
from future_self import CASE, choose, inputs

from kristina_brain.future_self import Pledge, Term, preview_future
from kristina_brain.promises import Event

LINES = {
    "blocked": "Я не могу выполнить это обещание.",
    "offer": "Предлагаю вместо этого предупредить об уходе заранее.",
    "release": "Прошу освободить меня от этого обещания.",
    "withdraw": "Я отзываю своё предложение.",
    "accept": "Я принимаю это предложение.",
    "reject": "Я отклоняю это предложение.",
    "trigger": "Подтверждаю, что условие наступило.",
    "kept": "Подтверждаю, что обещание выполнено.",
    "breach": "Подтверждаю, что обещание нарушено.",
    "impact": "Из-за этого мне пришлось отменить спектакль.",
    "acknowledge": "Я нарушила обещание и принимаю ответственность за последствия.",
    "remedy": "Чтобы исправить это, я предлагаю оплатить аренду зала.",
    "repaired": "Подтверждаю, что ущерб возмещён.",
}
STORIES = {
    "silence": ["blocked", "offer"],
    "declined": ["offer", "reject"],
    "withdrawn": ["release", "withdraw"],
    "changed": ["blocked", "offer", "accept", "kept"],
    "released": ["release", "accept"],
    "kept": ["kept"],
    "conditional": ["trigger", "kept"],
    "repair": ["release", "breach", "impact", "acknowledge", "remedy", "repaired"],
}


def message(record, kind, index):
    event = Event(f"event{index}", record.origin, kind, record.targets().get(kind, "missing"),
                  LINES[kind], Term("notice") if kind == "offer" else None)
    return replace(event, source="reply." + event.source) if event.own else event


async def append(brain, args, kind, minute, *, author="friend", evidence="confirmed", index=0):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    view = await preview_future(brain, "demo", **args)
    event = message(view.records[index], kind, minute)
    cues = view.event_cues("demo", event)
    if not cues or not await view.is_current(brain, "demo", **args):
        raise AssertionError((kind, view.status))
    if event.own:
        await send(brain, event.source.removeprefix("reply."), event.text, cues, minute)
    else:
        await observe(brain, event.source, event.text, cues, minute, author=author, kind=evidence)
    args["events"] += (event,)


async def scenario(path, name, sequence):
    args = inputs(replace(CASE, want="leave"), {}, {}) | dict(events=())
    rows = []

    async def record(step):
        view = await preview_future(brain, "demo", **args)
        if view.status != "ok":
            raise AssertionError((name, step, view.status))
        limit = next(o for o in view.options if o.proposal.key == "limit")
        item, = view.records
        rows.append(dict(step=step, record=asdict(item), targets=item.targets(),
                         paths=asdict(limit.outcomes[0]), turn=view.portrait.turn))

    brain = engine(path)
    await brain.start()
    try:
        key = "visit" if name == "conditional" else "fixed"
        await choose(brain, CASE, args["writings"], args["pledges"], key, "original", 1)
        await record("start")
        for i, step in enumerate(sequence, 2):
            await append(brain, args, step, i)
            await record(step)
        if name == "silence":
            brain.clock.advance(minutes=1440 * 30)
            await brain.ingest_message(scope_id="demo", event_id="aside", user_input="Другой вопрос.")
            await record("silence")
        if name != "repair":
            return rows
        for i in range(32):
            await brain.ingest_message(scope_id="demo", event_id=f"aside{i}", user_input="Продолжаем.")
        await brain.run_sleep_consolidation("demo")
        journal = json.dumps([args["writings"], {k: asdict(p) for k, p in args["pledges"].items()},
                              [asdict(e) for e in args["events"]]])
    finally:
        await brain.shutdown()
    words, pledges, events = json.loads(journal)
    args["writings"] = words
    args["pledges"] = {k: Pledge(v["partner"], v["topic"], Term(**v["term"])) for k, v in pledges.items()}
    args["events"] = tuple(Event(**(e | dict(replacement=Term(**e["replacement"]) if e["replacement"] else None)))
                           for e in events)
    brain = engine(path)
    brain.clock.set_utc(START + timedelta(days=100))
    await brain.start()
    try:
        await record("restart")
    finally:
        await brain.shutdown()
    return rows


async def replay(root):
    return {name: await scenario(root / (name + ".db"), name, steps) for name, steps in STORIES.items()}


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp))), ensure_ascii=False, indent=2))
