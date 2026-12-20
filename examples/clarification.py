"""Replay a clarification once per independent copy of the same synthetic scene."""
from __future__ import annotations

import asyncio
import json
import shutil
from collections import Counter
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from choice import EVENTS, PANEL, START, deliver, engine
from consequences import LINES, PAIR, PLAN
from forecast_review import record

from kristina_brain import BrainEngine, MemorySource
from kristina_brain.clarification import Clarification, preview_clarification, question_cues, response_cues
from kristina_brain.consequences import Response, consequence_cues
from kristina_brain.forecast_review import prepare_forecast

SCENE = PAIR | dict(scene_id="support")
IDENTITY = SCENE | dict(delivery_id="choice25")
INITIAL = "Я ожидал от тебя другого."
DATA = PANEL.with_name("2026-12-19-clarification.json")


async def observe(
    brain: BrainEngine, event: str, text: str, cues: list[str], minute: int,
    *, author: str = "kris", kind: str = "observed",
) -> None:
    await brain.ingest_message(scope_id="demo", event_id=event, user_input=text, memory_cues=cues)
    await brain.record_memory_source("demo", source=MemorySource(
        source_id=event, event_id=event, observer_id="writer", author_id=author, channel="observation",
        kind=kind, occurred_at=START + timedelta(minutes=minute),
    ))


async def send(brain: BrainEngine, receipt: str, text: str, cues: list[str], minute: int) -> None:
    event = "reply." + receipt
    sent = await brain.record_assistant_reply(scope_id="demo", reply_id=event, reply_text=text, memory_cues=cues)
    if not sent["accepted"]:
        raise RuntimeError(sent["reason"])
    await brain.record_memory_source("demo", source=MemorySource(
        source_id=event, event_id=event, observer_id="writer", author_id="writer", channel="reply",
        delivery_id=receipt, kind="statement", occurred_at=START + timedelta(minutes=minute),
    ))


async def seed(brain: BrainEngine, n: int = 24) -> None:
    for i, text in enumerate(EVENTS[:2], 1):
        await deliver(brain, i, text)
    for i in range(1, n + 1):
        await record(brain, i, "position")


async def trigger(
    brain: BrainEngine, text: str = INITIAL, *, observed: Response = "objection", receipt: str = "choice25",
    marked: bool = True, minute: int = 40,
) -> Clarification:
    identity = SCENE | dict(delivery_id=receipt)
    ticket = await prepare_forecast(
        brain, "demo", **identity, action=PLAN, selected_index=2, condition_id="ordinary",
    )
    if ticket is None:
        raise RuntimeError("missing forecast ticket")
    await send(brain, receipt, LINES[ticket.strategy], list(ticket.cues), minute)
    cues = consequence_cues("demo", **PAIR, delivery_id=receipt, label=observed)
    if marked:
        cues.extend(response_cues("demo", **identity, text=text))
    await observe(brain, "observed." + receipt, text, cues, minute + 1)
    return await preview_clarification(brain, "demo", **identity)


async def ask(brain: BrainEngine, view: Clarification) -> Clarification:
    if not view.question or not await view.is_current(brain, "demo", **IDENTITY):
        raise RuntimeError("no current question")
    codes = question_cues("demo", view, delivery_id="clarify", text=view.question)
    await send(brain, "clarify", view.question, codes, 42)
    return await preview_clarification(brain, "demo", **IDENTITY)


async def answer(
    brain: BrainEngine, text: str, *, receipt: str = "clarify", author: str = "kris",
    kind: str = "observed", minute: int = 43,
) -> Clarification:
    codes = response_cues("demo", **SCENE, delivery_id=receipt, text=text)
    await observe(brain, "answer", text, codes, minute, author=author, kind=kind)
    return await preview_clarification(brain, "demo", **IDENTITY)


async def replay(root: Path) -> dict[str, Any]:
    template = root / "waiting.db"
    brain = engine(template)
    await brain.start()
    try:
        await seed(brain)
        view = await trigger(brain)
        pending = await ask(brain, view)
        if pending.status != "waiting" or pending.question:
            raise AssertionError("silence caused a retry")
        await brain.run_sleep_consolidation("demo")
    finally:
        await brain.shutdown()

    counts: Counter[str] = Counter()
    results = []
    for case in json.loads(DATA.read_text(encoding="utf-8")):
        with TemporaryDirectory(dir=root) as tmp:
            db = Path(tmp) / "case.db"
            shutil.copyfile(template, db)
            brain = engine(db)
            await brain.start()
            try:
                current = await answer(brain, case["reply"])
                if current.status != "answered" or current.question or current.reading != case["actual"]:
                    raise AssertionError(case["id"])
                if not await current.is_current(brain, "demo", **IDENTITY):
                    raise AssertionError("unstable answer")
                counts[current.next_step] += 1
                results.append(dict(id=case["id"], reading=current.reading, step=current.next_step,
                                    draft=current.candidate_reply))
            finally:
                await brain.shutdown()
    return dict(initial=INITIAL, question=view.question, silence=pending.status, steps=dict(counts), cases=results)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp))), ensure_ascii=False, indent=2))
