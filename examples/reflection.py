"""Replaying the consequences of staying. The world confirms each event separately."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import deliver, engine
from clarification import observe, send
from value_conflicts import BINARY, COMBINE, SELF, teach

from kristina_brain.reflection import Decision, draft_intention, prepare_decision, reconsider, review_decision

PAIR = dict(observer_id="writer", partner_id="kris", context_id="trip")
MIXED = (1, 1, 0, -1)


async def seed(brain):
    # The synthetic observations in this replay span the first hour.
    brain.clock.advance(hours=1)
    await teach(brain)
    await deliver(brain, 9, f"Я купила обратный билет. Я поняла, что {SELF}.")
    await deliver(brain, 10, f"Я перенесла встречу. Я поняла, что {SELF}.")


async def choose(brain, n, *, situation=BINARY, scene=None):
    decision = await prepare_decision(
        brain, "demo", **PAIR, scene_id=scene or f"trip{n}", delivery_id=f"choice{n}",
        situation=situation, plan=("stay",),
    )
    if not await decision.is_current(brain, "demo", situation):
        raise AssertionError("stale choice")
    await send(brain, decision.delivery_id, "Я остаюсь.", decision.delivery_cues("demo"), n * 20)
    return decision


async def confirm(brain, d, n):
    await observe(brain, f"act{n}", "Ты осталась в городе.",
                  d.execution_cues("demo", executed=("stay",)), n * 20 + 1, kind="confirmed")


async def outcome(brain, d, n, effects=MIXED, **kwargs):
    await observe(brain, f"outcome{n}", "Получены сведения об итогах решения.",
                  d.outcome_cues("demo", effects=effects), n * 20 + 2, **kwargs)


async def later(brain, decisions, situation=BINARY):
    return await reconsider(
        brain, "demo", **PAIR, history=decisions, scene_id="trip3", situation=situation,
    )


async def recalled(brain, key):
    memory = await brain.recall_memory("demo", cues=["contact"], limit=16)
    return any(row.get("intention_id") == key for row in memory["working"])


async def replay(path):
    brain = engine(path)
    await brain.start()
    results = {}

    async def snapshot(key, d):
        value = await review_decision(brain, "demo", d)
        results[key] = asdict(value)
        return value

    try:
        await seed(brain)
        first = await choose(brain, 1)
        await snapshot("statement", first)
        await confirm(brain, first, 1)
        await snapshot("executed", first)
        await outcome(brain, first, 1, (1, 1, 0, None))
        await snapshot("partial", first)
        await observe(brain, "distance", "После этого мы стали реже общаться.",
                      first.outcome_cues("demo", effects=(None, None, None, -1)), 24)
        result = await snapshot("complete", first)
        if result.seek != ("closeness",) or not await result.is_current(brain, "demo", first):
            raise AssertionError("no verified basis for the proposed reminder")
        results["one_case"] = asdict(await later(brain, (first,)))
        second = await choose(brain, 2)
        await confirm(brain, second, 2)
        await outcome(brain, second, 2)
        pair = (first, second)
        results["two_cases"] = asdict(await later(brain, pair))
        if results["two_cases"]["reconsider"] != (("autonomy", "closeness"),):
            raise AssertionError("no repeated tension")
        # This is a separate, accepted first-person commitment, not an inferred action.
        draft = await draft_intention(brain, "demo", second)
        if draft is None:
            raise AssertionError("missing draft")
        results["draft"] = draft.text
        await send(brain, "commitment", draft.text, ["contact"], 44)
        key = draft.key
        await brain.remember_intention(
            "demo", intention_id=key, reply_id="reply.commitment", topic="contact",
            target=draft.target, requires=draft.requires,
        )
        receipts = [d.model_dump_json() for d in pair]
        await brain.run_sleep_consolidation("demo")
    finally:
        await brain.shutdown()
    brain = engine(path)
    await brain.start()
    try:
        brain.clock.advance(hours=1)
        decisions = tuple(Decision.model_validate_json(s) for s in receipts)
        results["restart"] = asdict(await later(brain, decisions))
        visible = [await recalled(brain, key)]
        await observe(brain, "other", "Мы снова обсуждаем поездку.", [], 46)
        await brain.observe_scene("demo", event_id="other", source="observed", facts=draft.requires[:1])
        visible.append(await recalled(brain, key))
        await observe(brain, "together", "Мы снова решаем, поедем ли вместе.", [], 47)
        await brain.observe_scene("demo", event_id="together", source="observed", facts=draft.requires[1:])
        visible.append(await recalled(brain, key))
        results["new_opportunity"] = asdict(await later(brain, decisions, COMBINE))
        await observe(brain, "checked", "Ты проверила, что мы сможем созвониться.", [], 48, kind="confirmed")
        await brain.observe_scene("demo", event_id="checked", source="confirmed", facts=[draft.target])
        await brain.resolve_intention_memory("demo", intention_id=key, event_id="checked", outcome="completed")
        visible.append(await recalled(brain, key))
        results["reminder"] = visible
        if visible != [False, False, True, False]:
            raise AssertionError(visible)
    finally:
        await brain.shutdown()
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "reflection.db")), ensure_ascii=False, indent=2))
