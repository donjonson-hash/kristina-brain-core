"""Two scripted histories, one quiet interval, no language model or transport."""
from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, engine

from kristina_brain import MemorySource
from kristina_brain.imagination import AspirationContext, preview_imagination
from kristina_brain.self_model import Practice, statement_cues

SCOPE = "demo"
AUTHOR = "writer"
PRACTICE = Practice(("write", "read"), ("write",), "читаю вслух", "читать вслух", "когда пишу рассказ")
CONTEXT = AspirationContext(partner_id="friend", context_id="story", practice=PRACTICE)
WISH = "Я хочу научиться читать вслух, когда пишу рассказ."
HABIT = "Я обычно читаю вслух, когда пишу рассказ."
WITHDRAW = "Я отказываюсь от цели читать вслух, когда пишу рассказ."
LEMON = [{"subject": "lemon", "relation": "location", "value": "cup"}]


async def _record(brain, receipt, text, kind="statement"):
    brain.clock.advance(minutes=1)
    event = "reply." + receipt
    cues = ["theme.story"]
    if kind == "statement":
        codes = statement_cues(
            SCOPE, observer_id=AUTHOR, partner_id=CONTEXT.partner_id, context_id=CONTEXT.context_id,
            practice=PRACTICE, delivery_id=receipt, text=text,
        )
        if not codes:
            raise AssertionError("the scripted statement was not recognized")
        cues.extend(codes)
    sent = await brain.record_assistant_reply(
        scope_id=SCOPE, reply_id=event, reply_text=text, memory_cues=cues,
    )
    if not sent["accepted"]:
        raise AssertionError(sent["reason"])
    await brain.record_memory_source(SCOPE, source=MemorySource(
        source_id=event, event_id=event, channel="reply", delivery_id=receipt,
        observer_id=AUTHOR, author_id=AUTHOR, kind=kind, occurred_at=brain.clock.now_utc(),
    ))


async def _preview(brain):
    return await preview_imagination(brain, SCOPE, observer_id=AUTHOR, seed=69, aspiration=CONTEXT)


async def _probe(brain):
    recall = await brain.recall_memory(SCOPE, cues=["theme.story"], probe=LEMON)
    status = recall["probe"]["status"]
    if status != "unknown":
        raise AssertionError("a fictional lemon became evidence about the world")
    return status


async def _scenario(database: Path, statement: str):
    brain = engine(database)
    await brain.start()
    try:
        await _record(brain, "story", "В моём рассказе лимон плавает в чашке.", "fiction")
        await _record(brain, "practice", statement)
    finally:
        await brain.shutdown()

    brain = engine(database)
    brain.clock.set_utc(START + timedelta(days=2))
    await brain.start()
    try:
        # No incoming turn or reminder about the story between restart and preview.
        view = await _preview(brain)
        if view.status != "imagined":
            raise AssertionError(view.status)
        branches = [
            [dict(source_id=f.source_id, kind=f.kind) for f in branch.fragments]
            for branch in view.branches
        ]
        if not any(f["source_id"] == "reply.story" and f["kind"] == "fiction" for b in branches for f in b):
            raise AssertionError("the story fragment lost its origin")
        if statement == WISH:
            if not view.wish or view.wish.source_id != "reply.practice" or view.wish.plan != PRACTICE.doing:
                raise AssertionError("the expressed wish was not recovered")
        elif view.wish is not None:
            raise AssertionError("a habit was misread as a wish")
        result = dict(
            status=view.status, branches=branches, lemon=await _probe(brain),
            wish=dict(source_id=view.wish.source_id, plan=view.wish.plan) if view.wish else None,
        )
        # Apply the same later statement in both histories, outside the private preview.
        await _record(brain, "withdraw", WITHDRAW)
        after = await _preview(brain)
        if after.status != "imagined" or after.wish is not None:
            raise AssertionError("withdrawal must leave imagination available without an active wish")
        result["after_withdrawal"] = dict(status=after.status, wish=None, lemon=await _probe(brain))
        return result
    finally:
        await brain.shutdown()


async def replay(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return {
        "wish": await _scenario(path / "wish.db", WISH),
        "habit": await _scenario(path / "habit.db", HABIT),
    }


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        print(json.dumps(asyncio.run(replay(Path(root))), ensure_ascii=False, indent=2))
