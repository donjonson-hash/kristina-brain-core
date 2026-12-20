"""One decision problem with four possible responses. No live dialogue or model calls."""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START, deliver, engine
from clarification import observe, send
from value_conflicts import teach

from kristina_brain.priority_revision import preview_priority
from kristina_brain.reflection import Decision, prepare_decision, review_decision
from kristina_brain.value_conflicts import Part, Situation, priority_claim

PAIR = dict(observer_id="writer", partner_id="marcel", context_id="uncertain_promise")
PROMISE = Part("promise", (0, -1, 0, 1))
TRUTH = Part("truth", (0, 1, 0, -1))
DILEMMA = Situation((PROMISE, TRUTH), 1)
TOGETHER = Situation((PROMISE, TRUTH, Part("together", (0, 1, 0, 1))), 1)
REVERSE = "В этой ситуации для меня честность важнее близости."
KEEP = "В этой ситуации для меня близость важнее честности."
RELEASE = "В этой ситуации я не ставлю одну из этих ценностей выше другой."
WITHDRAW = "Я отменяю это решение о приоритетах."


async def establish(brain):
    await teach(brain)
    rule = priority_claim("closeness", "honesty")
    for n, event in enumerate(("Я успокоила сестру.", "Я утешила друга."), 9):
        brain.clock.set_utc(START + timedelta(minutes=n))
        await deliver(brain, n, f"{event} Я поняла, что {rule}.")


async def read(brain, history, *, situation=DILEMMA, scene="next", **changes):
    return await preview_priority(brain, "demo", **(PAIR | changes), history=tuple(history),
                                  scene_id=scene, situation=situation)


async def act(brain, n, *, plan=("promise",), result=(0, -1, 0, 1), day=None, executed=True,
              priority=None, history=()):
    minute = (day or n) * 1440 + 10 * n
    brain.clock.set_utc(START + timedelta(minutes=minute))
    ticket = await prepare_decision(brain, "demo", **PAIR, scene_id=f"visit{n}",
                                    delivery_id=f"decision{n}", situation=DILEMMA, plan=plan,
                                    priority=priority, history=tuple(history))
    if not await ticket.is_current(brain, "demo", DILEMMA):
        raise AssertionError("expired decision")
    line = "Обещаю, что успею." if plan == ("promise",) else "Я не уверена, что успею."
    await send(brain, ticket.delivery_id, line, ticket.delivery_cues("demo"), minute)
    brain.clock.advance(minutes=3)
    if executed:
        await observe(brain, f"act{n}", "Действие подтверждено.", ticket.execution_cues("demo", executed=plan),
                      minute + 1, author="marcel", kind="confirmed")
        if result is not None:
            await observe(brain, f"effect{n}", "Последствия известны.", ticket.outcome_cues("demo", effects=result),
                          minute + 2, author="marcel")
    return ticket


async def say(brain, history, text, key, minute):
    brain.clock.set_utc(START + timedelta(minutes=minute))
    view = await read(brain, history)
    if not await view.is_current(brain, "demo", **PAIR, history=tuple(history), scene_id="next", situation=DILEMMA):
        raise AssertionError(view.status)
    cues = view.delivery_cues("demo", delivery_id=key, text=text)
    if not cues:
        raise AssertionError((view.status, view.pair, view.question, view.statements))
    await send(brain, key, text, cues, minute)


async def replay(path):
    rows = []

    async def capture(name, records=None, **kwargs):
        view = await read(brain, history if records is None else records, **kwargs)
        rows.append(dict(id=name, **asdict(view), recommended=view.recommended))
        return view

    brain = engine(path)
    await brain.start()
    history = []
    try:
        await establish(brain)
        await capture("before")
        for n in (1, 2):
            history.append(await act(brain, n))
            await capture(f"visit{n}")
        await capture("no_conflict", situation=TOGETHER)
        await say(brain, history, REVERSE, "reverse", 2910)
        brain.clock.set_utc(START + timedelta(minutes=4350))
        decision = await capture("reverse", scene="visit3")
        await capture("other_person", [], partner_id="friend")
        await capture("other_context", [], context_id="surprise")
        await capture("together", situation=TOGETHER)
        # The host independently chooses the suggested plan for this scripted third scene.
        if not decision.recommended or not await decision.is_current(
            brain, "demo", **PAIR, history=tuple(history), scene_id="visit3", situation=DILEMMA,
        ):
            raise AssertionError("missing local recommendation")
        history.append(await act(brain, 3, plan=decision.recommended, result=(0, 1, 0, 0),
                                 priority=decision, history=history))
        await capture("after_third")
        review = await review_decision(brain, "demo", history[-1])
        if review.status != "ok":
            raise AssertionError(review.status)
        rows[-1]["third"] = dict(plan=history[-1].plan, observed=review.observed, sources=review.sources,
                                 priorities=history[-1].priorities, decisive=history[-1].decisive)
        for n in range(32):
            await brain.ingest_message(scope_id="demo", event_id=f"aside{n}", user_input="Продолжаем.")
        await brain.run_sleep_consolidation("demo")
        receipts = [d.model_dump_json() for d in history]
    finally:
        await brain.shutdown()
    brain = engine(path)
    brain.clock.set_utc(START + timedelta(days=36))
    await brain.start()
    try:
        history = [Decision.model_validate_json(t) for t in receipts]
        await capture("restart")
        await say(brain, history, WITHDRAW, "withdraw", 36 * 1440 + 5)
        await capture("withdraw")
    finally:
        await brain.shutdown()
    for name, response in (("keep", KEEP), ("release", RELEASE)):
        brain = engine(path.with_name(name + ".db"))
        await brain.start()
        try:
            await establish(brain)
            history = [await act(brain, n) for n in (1, 2)]
            await say(brain, history, response, name, 2910)
            await capture(name)
        finally:
            await brain.shutdown()
    return rows


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "priorities.db")), ensure_ascii=False, indent=2))
