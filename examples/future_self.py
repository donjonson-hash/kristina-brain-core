"""A scripted theatre season. No model calls, live conversations or scheduled actions."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path as File
from tempfile import TemporaryDirectory

from choice import START, engine
from clarification import send

from kristina_brain.future_self import Future, Path, Pledge, Proposal, Question, Term, preview_future

STAY = Path("stay", False, ("season", "notice", "visit"))
TALK = Path("talk", True, ("notice",))
SILENT = Path("silent", True, ())
VISIT = Proposal("visit", "Я обещаю приехать, если откроют зал.", ("support",), Term("visit", "hall"))
CASE = Question("friend", "theatre", "support", (
    Proposal("fixed", "Я обещаю остаться до конца сезона.", ("support",), Term("season")),
    Proposal("notice", "Я обещаю предупредить об уходе.", ("support", "leave"), Term("notice")),
    Proposal("limit", "Я не обещаю остаться до конца сезона.", ("leave",)),
    VISIT,
    Proposal("hope", "Я приеду, если откроют зал.", ("support",)),
), (
    Future("later", (STAY, TALK, SILENT)),
    Future("open", (STAY, TALK, SILENT), yes=("hall",)),
    Future("cancelled", (TALK, SILENT), no=("hall",)),
    Future("offline", (SILENT,), no=("hall",)),
    Future("trapped", (STAY,), yes=("hall",)),
))


def inputs(question, words, pledges):
    return dict(observer_id="writer", decisions=(), question=question, writings=words, pledges=pledges)


async def choose(brain, q, words, pledges, key, receipt, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    args = inputs(q, words, pledges)
    view = await preview_future(brain, "demo", **args)
    text = next(p.text for p in q.proposals if p.key == key)
    cues, record = view.delivery("demo", key=key, delivery_id=receipt, text=text)
    if not cues or not await view.is_current(brain, "demo", **args):
        raise AssertionError(view.status)
    await send(brain, receipt, text, cues, minute)
    words[receipt] = text
    if record:
        pledges[receipt] = record


async def replay(path):
    words, pledges, rows = {}, {}, []
    changed = replace(CASE, want="leave")

    async def record(name, q):
        view = await preview_future(brain, "demo", **inputs(q, words, pledges))
        if view.status != "ok":
            raise AssertionError(view.status)
        rows.append(dict(id=name, **asdict(view)))

    brain = engine(path)
    await brain.start()
    try:
        await record("before", CASE)
        await choose(brain, CASE, words, pledges, "notice", "first", 1)
        await record("promised", CASE)
        await record("changed", changed)
        await choose(brain, changed, words, pledges, "limit", "second", 2)
        await record("refused", changed)
        await record("other", replace(changed, partner="editor"))
        await record("unknown", replace(changed, want=None))
        await choose(brain, changed, words, pledges, "visit", "third", 3)
        await record("both", changed)
        for i in range(32):
            await brain.ingest_message(scope_id="demo", event_id=f"aside{i}", user_input="Продолжаем.")
        await brain.run_sleep_consolidation("demo")
        journal = json.dumps([words, {k: asdict(p) for k, p in pledges.items()}])
    finally:
        await brain.shutdown()

    brain = engine(path)
    brain.clock.set_utc(START + timedelta(days=100))
    await brain.start()
    try:
        words, raw = json.loads(journal)
        pledges = {k: Pledge(p["partner"], p["topic"], Term(**p["term"])) for k, p in raw.items()}
        await record("restart", changed)
    finally:
        await brain.shutdown()
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(File(tmp) / "story.db")), ensure_ascii=False, indent=2))
