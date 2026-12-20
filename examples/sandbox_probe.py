"""Offline observations of the actual sandbox, with a fixed private journal per condition."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from collections import Counter
from contextlib import asynccontextmanager, closing, contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from imagination import AUTHOR, CONTEXT, HABIT, PRACTICE, WISH, WITHDRAW
from interaction import AT, CASE, FIRST, LINK, PROFILE, SCENE, SCOPE, scripted, seed

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.dialogue import dialogue_proactive_block_reason
from kristina_brain.imagination import Budget, preview_imagination
from kristina_brain.interaction import Context, Settings
from kristina_brain.self_model import statement_cues

SEEDS = range(1001, 1025)
MINUTES = (0, 10, 30, 60)
STORY = "В моём рассказе лимон плавает в чашке."
FUTURES = {
    "harbor": "Возможно, я прочту рассказ на причале.",
    "stage": "Возможно, я прочту рассказ на сцене.",
    "studio": "Возможно, я запишу рассказ в студии.",
}
ARMS = ("empty", "story", "habit", "wish", "withdrawn", "fiction", "unlinked", "unchecked")


@asynccontextmanager
async def world(path, at):
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=PROFILE, clock=FixedClock(at))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


@contextmanager
def passive(path):
    # Another connection observes every commit, including a write followed by a repair.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        before = db.execute("PRAGMA data_version").fetchone()
        yield
        if db.execute("PRAGMA data_version").fetchone() != before:
            raise AssertionError("a passive observation committed a database change")


async def put(brain, key, line, kind, themes, *, proactive=False):
    brain.clock.advance(minutes=1)
    cues = list(themes)
    if kind == "statement":
        codes = statement_cues(SCOPE, observer_id=AUTHOR, partner_id=CONTEXT.partner_id,
                               context_id=CONTEXT.context_id, practice=PRACTICE, delivery_id=key, text=line)
        if not codes:
            raise AssertionError("unrecognised practice")
        cues.extend(codes)
    reply = await brain.record_assistant_reply(
        scope_id=SCOPE, reply_id=key, reply_text=line, memory_cues=cues, is_proactive=proactive,
    )
    if not reply["accepted"]:
        raise AssertionError(reply["reason"])
    await brain.record_memory_source(SCOPE, source=MemorySource(
        source_id=key, event_id=key, delivery_id=key, observer_id=AUTHOR, author_id=AUTHOR,
        occurred_at=brain.clock.now_utc(), kind=kind, channel="reply",
    ))


async def history(brain, arm):
    if arm == "empty":
        return
    # Preserve words, timestamps and provenance when removing the association edges.
    def labels(*keys):
        return [] if arm == "unlinked" else ["theme." + k for k in keys]

    await put(brain, "story", STORY, "fiction", labels(*FUTURES, "voice"), proactive=True)
    if arm == "story":
        return
    for name, line in FUTURES.items():
        await put(brain, name, line, "hypothesis", labels(name))
    await put(brain, "voice", HABIT if arm == "habit" else WISH,
              "fiction" if arm == "fiction" else "statement", labels("voice"))
    if arm == "withdrawn":
        await put(brain, "withdraw", WITHDRAW, "statement", labels("voice"))


def paths(view):
    return tuple(tuple(f.source_id for f in b.fragments) for b in view.branches)


async def measure(brain, arm, minute):
    brain.clock.set_utc(AT + timedelta(minutes=minute))
    results = []
    dialogue = await brain.store.get_dialogue_state(SCOPE)
    blocked = dialogue_proactive_block_reason(dialogue, brain.clock.now_utc())
    if arm != "empty" and blocked != "awaiting_user_turn":
        raise AssertionError("the outreach control is not blocked")
    for number in SEEDS:
        view = await preview_imagination(brain, SCOPE, observer_id=AUTHOR, seed=number,
                                         aspiration=None if arm == "unchecked" else CONTEXT,
                                         budget=Budget(branches=1, depth=2))
        if arm == "empty" and view.status == "quiet":
            results.append(("quiet", False))
            continue
        if not await view.is_current(brain, SCOPE, observer_id=AUTHOR):
            raise AssertionError((arm, minute, number, view.status))
        branch, = view.branches
        ids, = paths(view)
        if branch.origin != "imagination" or len(ids) != len(set(ids)) or arm == "empty":
            raise AssertionError("unexpected branch")
        for frag in branch.fragments:
            expected = ("fiction" if frag.source_id == "story" or (arm == "fiction" and frag.source_id == "voice")
                        else "hypothesis" if frag.source_id in FUTURES else "statement")
            if frag.kind != expected or frag.author_id != AUTHOR:
                raise AssertionError("changed provenance")
        if arm == "unlinked" and len(ids) > 1:
            raise AssertionError("shared words became a link")
        if bool(view.wish) != (arm == "wish" and "voice" in ids):
            raise AssertionError("wish without current, selected evidence or missed wish")
        if view.wish and (view.wish.source_id != "voice" or view.wish.plan != PRACTICE.doing):
            raise AssertionError("wrong practice")
        results.append(("+".join(ids), bool(view.wish)))
    return blocked, results


async def panel(path, arm):
    async with world(path, AT - timedelta(minutes=6)) as brain:
        await history(brain, arm)
    # Each source keeps its original timestamp through restart and all scheduled reads.
    async with world(path, AT) as brain:
        with passive(path):
            rows = [await measure(brain, arm, minute) for minute in MINUTES]
            probe = await brain.recall_memory(SCOPE, cues=["theme.voice"], probe=[
                {"subject": "lemon", "relation": "location", "value": "cup"},
            ])
            if probe["probe"]["status"] != "unknown":
                raise AssertionError("fiction became a fact")
            first = rows[0][1]
            return {
                "first_seeds": {label: [n for n, (item, _) in zip(SEEDS, first, strict=True) if item == label]
                                for label in sorted({item for item, _ in first})},
                "blocked": [reason for reason, _ in rows],
                "wishes": [sum(wish for _, wish in row) for _, row in rows],
                "paths": [dict(sorted(Counter(item for item, _ in row).items())) for _, row in rows],
                "changes_vs_first_by_seed": [[n for n, x, y in zip(SEEDS, first, row, strict=True) if x != y]
                                             for _, row in rows[1:]],
            }


async def wish_only(path):
    async with world(path, AT - timedelta(minutes=2)) as brain:
        await put(brain, "story", STORY, "fiction", ["theme.voice"], proactive=True)
        await put(brain, "voice", WISH, "statement", ["theme.voice"])
        settings = Settings(seed=17, aspiration=CONTEXT)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            counts = Counter()
            for minute in range(61):
                brain.clock.set_utc(AT + timedelta(minutes=30 + minute))
                frame = await cycle.observe()
                if frame.imagination is None or frame.imagination.status != "imagined" or frame.reading is None:
                    raise AssertionError((minute, frame.status))
                counts["wishes"] += int(frame.imagination.wish is not None)
                counts["intentions"] += int(frame.reading.intention is not None)
                counts["message_decisions"] += int(frame.outreach == "message")
            counts["jobs"] = len(await brain.store.list_intentions(SCOPE))
            if counts["wishes"] == 0 or counts["intentions"] or counts["message_decisions"] or counts["jobs"]:
                raise AssertionError(counts)
            return {"observations": 61, **counts}


async def theatre(path, arm):
    async with world(path, AT - timedelta(minutes=62)) as brain:
        writings, pledges, draft, job = await seed(brain, "notice", True)
        if arm != "original":
            await put(brain, "story", STORY, "fiction", ["theme.voice"])
            await put(brain, "voice", WISH, "statement", ["theme.voice"])
        settings = Settings(context=Context(question=CASE, writings=writings, pledges=pledges, scene=SCENE),
                            link=LINK, seed=17, aspiration=CONTEXT if arm == "checked" else None)
        prompts = []

        async def pause(prompt):
            prompts.append(prompt)
            return await scripted(action="pause", minutes=30)(prompt)

        start = brain.clock.now_utc()
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        rest = await cycle.recover(pause, context=FIRST)
        if rest.imagination is not None or rest.return_status != "resting":
            raise AssertionError("expected an uninterrupted break")
        prompt, = prompts
        if any(t in prompt for t in (STORY, WISH)) or ("ранее высказанное желание" in prompt) != (arm == "checked"):
            raise AssertionError("unexpected disclosure or attribution in recovery request")
        trace, images, wishes, states = [], Counter(), 0, []
        with passive(path):
            brain.clock.set_utc(start + timedelta(minutes=29))
            resting = await preview_imagination(brain, SCOPE, observer_id=AUTHOR, seed=17)
            if resting.status != "quiet":
                raise AssertionError("sandbox bypassed rest")
            for minute in range(33):
                brain.clock.set_utc(start + timedelta(minutes=30 + minute))
                frame = await cycle.observe()
                view = frame.imagination
                if (view is None or not await view.is_current(brain, SCOPE, observer_id=AUTHOR)
                        or frame.return_status != "pending" or frame.reading is None):
                    raise AssertionError((arm, minute, frame.status))
                images[paths(view)] += 1
                wishes += int(view.wish is not None)
                trace.append((frame.reading, frame.assessment, frame.outlook, frame.outreach, frame.return_status))
                if not states or states[-1][1] != frame.status:
                    states.append([minute, frame.status])
            if await brain.store.planned_intention(SCOPE) != job or await brain.get_artifacts(SCOPE) != [draft]:
                raise AssertionError("interrupted work changed")
        return {
            "images": [{"paths": p, "observations": n} for p, n in images.items()],
            "operations": sorted({t[0].intention.operation for t in trace if t[0].intention}),
            "wish_readings": wishes, "states": states, "outreach": sorted({t[3] for t in trace}),
            "rest_at_minute_29": resting.status, "job": frame.return_status,
        }, trace


async def replay():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        journals = {arm: await panel(root / (arm + ".db"), arm) for arm in ARMS}
        if not journals["wish"]["first_seeds"] == journals["habit"]["first_seeds"] == journals["unchecked"]["first_seeds"]:
            raise AssertionError("the first paths differed across matched histories")
        alone = await wish_only(root / "alone.db")
        runs, traces = {}, {}
        for arm in ("original", "unchecked", "checked"):
            runs[arm], traces[arm] = await theatre(root / ("theatre-" + arm + ".db"), arm)
        if (runs["unchecked"]["images"] != runs["checked"]["images"] or not runs["checked"]["wish_readings"]
                or runs["unchecked"]["wish_readings"] or traces["unchecked"] != traces["checked"]):
            raise AssertionError("the matched comparison failed")
        return {
            "mode": "scripted_private_associations", "minutes": MINUTES, "seeds": [SEEDS.start, SEEDS.stop - 1],
            "reads": len(ARMS) * len(MINUTES) * len(SEEDS), "panel": journals, "wish_only": alone, "theatre": runs,
            "matched_attention_cost_intention_forecast_outreach_and_job_status": True, "passive_commits": 0,
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, indent=2))
