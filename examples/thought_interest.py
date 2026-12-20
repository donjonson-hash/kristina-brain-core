"""Matched histories, permuted alternatives and no language model or transport."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import timedelta
from itertools import permutations
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from sandbox_probe import AT, AUTHOR, FUTURES, SCOPE, STORY, passive, paths, put, scripted, world

from kristina_brain import Appraisal, MemorySource
from kristina_brain.imagination import Budget
from kristina_brain.interaction import Settings

DETAIL = {
    "harbor": ("tide", "Возможно, прилив заглушит конец рассказа."),
    "stage": ("curtain", "Возможно, занавес ещё будет закрыт."),
    "studio": ("echo", "Возможно, в записи будет слышно эхо."),
}
PAST = {
    "harbor": "У причала разгружают лодки.",
    "stage": "В театре идёт репетиция.",
    "studio": "В студии настраивают микрофон.",
}
SEEDS = range(1001, 1005)
ARMS = {
    "harbor": (5, 0, 0), "stage": (0, 5, 0), "studio": (0, 0, 5),
    "equal": (5, 5, 0), "neutral": (0, 0, 0), "low": (5, 0, 0),
    "competing": (5, 4, 0), "diluted": (2, 0, 0),
}


async def past(path, counts):
    # Each place occurs on every day. Only the past reactions differ.
    async with world(path, AT - timedelta(days=5)) as brain:
        for day in range(5):
            for i, (key, count) in enumerate(zip(PAST, counts, strict=True)):
                at = AT - timedelta(days=5-day) + timedelta(minutes=i)
                brain.clock.set_utc(at)
                event = f"day{day}.{key}"
                reaction = "curiosity" if day < count else "neutral"
                turn = await brain.ingest_message(
                    scope_id=SCOPE, event_id=event, user_input=PAST[key], memory_cues=["topic." + key],
                    explicit_appraisal=Appraisal(reaction, 0.5, PAST[key], "keep", "", ""),
                )
                if not turn["event_applied"] or turn["scheduled_intention_id"]:
                    raise AssertionError("missing or actionable past event")
                await brain.record_memory_source(SCOPE, source=MemorySource(
                    source_id=event, event_id=event, observer_id=AUTHOR, author_id="host",
                    channel="observation", kind="observed", occurred_at=at,
                ))


async def prepare(path, order, *, low=False):
    async with world(path, AT - timedelta(minutes=7)) as brain:
        await put(brain, "story", STORY, "fiction", ["theme." + name for name in FUTURES], proactive=True)
        for key in order:
            detail, words = DETAIL[key]
            cues = ["theme." + detail, "topic." + key]
            await put(brain, key, FUTURES[key], "hypothesis", ["theme." + key, *cues])
            await put(brain, detail, words, "hypothesis", cues)
        fast = await brain.store.load_fast_state(SCOPE)
        fast["state"]["curiosity"] = 0.0 if low else 0.85
        fast["updated_at"] = AT.isoformat()
        await brain.store.save_fast_state_atomic(SCOPE, fast)
        local = await brain.homeostasis.load_state(SCOPE)
        local.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(SCOPE, local)


async def sample(path, number):
    settings = Settings(seed=number, selective_imagination=True, imagination_budget=Budget(1, 2))
    async with world(path, AT) as brain:
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        pause = await cycle.recover(scripted(action="pause", minutes=30))
        if pause.imagination is not None:
            raise AssertionError("read during break")
        rows = []
        with passive(path):
            for minute in range(5):
                brain.clock.set_utc(AT + timedelta(minutes=30 + minute))
                frame = await cycle.observe()
                view = frame.imagination
                if (not view or not frame.reading or frame.reading.intention or frame.outreach == "message"
                        or view.wish or view.status not in ("imagined", "quiet")):
                    raise AssertionError((number, minute, frame))
                report = view.interest
                if report is None:
                    if frame.thought_step != "quiet" or view.branches:
                        raise AssertionError("missing explanation or spontaneous restart")
                    continue
                if minute == 0 and {item.source_id for item in report.options} != set(FUTURES):
                    raise AssertionError("unequal candidate sets")
                if view.branches and not await view.is_current(brain, SCOPE, observer_id=AUTHOR):
                    raise AssertionError("stale image")
                rows.append({
                    "minute": minute, "step": frame.thought_step, "reason": report.reason,
                    "path": paths(view)[0] if view.branches else (), "capacity": round(report.capacity, 6),
                    "options": [[o.source_id, o.days, o.curious_days, o.visits, round(o.score, 6)]
                                for o in report.options],
                })
            if await brain.store.list_intentions(SCOPE):
                raise AssertionError("job created")
        return rows


async def experiment(root, seeds=SEEDS, orders=None):
    orders = list(permutations(FUTURES)) if orders is None else orders
    records, results = [], {}
    for name, counts in ARMS.items():
        base = root / (name + ".db")
        await past(base, counts)
        totals = Counter()
        for order in orders:
            ready = root / "ready.db"
            copyfile(base, ready)
            await prepare(ready, order, low=name == "low")
            for number in seeds:
                path = root / "trial.db"
                copyfile(ready, path)
                rows = await sample(path, number)
                first = rows[0]
                totals[first["path"][-1] if first["path"] else first["reason"]] += 1
                records.append((name, order, number, rows))
        results[name] = dict(totals)
    return results, records


def verify(results, records):
    signatures = {}
    matched = {}
    for name, order, number, rows in records:
        if name in FUTURES:
            expected = [("story", name), (name, DETAIL[name][0]), ()]
            if [row["path"] for row in rows] != expected or len(rows[-1]["options"]) != 2:
                raise AssertionError("wrong choice, continuation or early stop")
            block = matched.setdefault((order, number), {})
            block[name] = rows[0]["capacity"]
        elif name == "competing":
            expected = [("story", "harbor"), ("story", "stage"), ("stage", "curtain"), ()]
            if [row["path"] for row in rows] != expected or rows[1]["step"] != "alternative":
                raise AssertionError("did not switch while the tip remained available")
            if "tide" not in {opt[0] for opt in rows[1]["options"]}:
                raise AssertionError("missing alternative")
        else:
            reason = {"equal": "tie", "neutral": "insufficient", "low": "weak", "diluted": "weak"}[name]
            if len(rows) != 1 or rows[0]["reason"] != reason or rows[0]["path"]:
                raise AssertionError("unexpected selection")
        if rows != signatures.setdefault(name, rows):
            raise AssertionError("order or seed changed the assessment")
    if any(set(block) != set(FUTURES) or len(set(block.values())) != 1 for block in matched.values()):
        raise AssertionError("unmatched capacity or missing history")
    return {
        "mode": "synthetic_appraisals", "seeds": list(SEEDS), "orders": list(permutations(FUTURES)),
        "curious_days_out_of_five": ARMS, "history_columns": list(PAST),
        "matched_blocks": len(matched), "copies": len(records), "observations": 5 * len(records),
        "first_choice_or_stop": results, "option_columns": ["source_id", "days", "curious_days", "visits", "score"],
        "identical_traces_across_all_orders_and_seeds": signatures, "passive_commits": 0,
    }


async def replay():
    with TemporaryDirectory() as directory:
        return verify(*await experiment(Path(directory)))


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, indent=2))
