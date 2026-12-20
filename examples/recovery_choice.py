"""Independent recovery trials on copies of a fictional theatre scene.

The CLI supplies scripted responses. The heartbeat only evaluates initiative.
No message is delivered and no task or action described by a participant runs.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from choice import START
from future_self import CASE, choose, inputs

from kristina_brain import DEFAULT_PROFILE, Appraisal, AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.future_self import preview_future
from kristina_brain.recovery_choice import commit_recovery, request_recovery
from kristina_brain.respite import preview_respite

SCOPE = "demo"
AT = START + timedelta(days=1, hours=10)
PROFILE = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, daytime_recovery=True, homeostasis_in_decisions=True)
FIRST = "В театре затопило сцену."
SECOND = "Вода добралась до кулис."
# A separate prompt-only condition. No extra turn or hidden choice in the stored scene.
UPDATE = "В том же сообщении уточняют, что все в безопасности, помощь уже на месте и репетицию отменили. "


@asynccontextmanager
async def session(path):
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=PROFILE, clock=FixedClock(AT))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def stimulus(brain, key, message):
    turn = await brain.ingest_message(
        scope_id=SCOPE, event_id=key, user_input=message,
        explicit_appraisal=Appraisal("concern", 0.90, message, "keep", "театр", "Жду информации."),
    )
    if not turn["event_applied"]:
        raise RuntimeError("Missing synthetic turn")


async def commitment(brain, journals):
    view = await preview_future(brain, SCOPE, **journals)
    if view.status != "ok" or len(view.records) != 1 or view.records[0].status != "active":
        raise RuntimeError("Expected the original promise to remain active")
    return view.records[0]


async def seed(path):
    journals = inputs(CASE, {}, {})
    async with session(path) as brain:
        minute = int((AT - START).total_seconds() // 60) - 1
        await choose(brain, CASE, journals["writings"], journals["pledges"], "fixed", "season", minute)
        brain.clock.set_utc(AT)
        await stimulus(brain, "flood", FIRST)
        original = await commitment(brain, journals)
    return journals, original


async def branch(path, journals, original, actor, *, rotation=0, update=""):
    async with session(path) as brain:
        context = (
            "Ты Кристина, тебе 25 лет, ты писательница из Стокгольма. Сейчас десять утра. "
            f"Твои слова подруге — «{journals['writings']['season'].rstrip('.')}». "
            f"Только что пришло сообщение «{FIRST.rstrip('.')}». "
            f"{update}Решение за тобой."
        )
        plan = await request_recovery(brain, SCOPE, actor, context=context, rotation=rotation)
        # Record the proposed action before advancing time. The free description stays private.
        choice = {"action": plan.action, "minutes": plan.minutes, "has_method": plan.method is not None}
        current = await commit_recovery(brain, SCOPE, plan)
        if current.pressure != plan.before.pressure or current.cognitive != plan.before.cognitive:
            raise RuntimeError("The choice changed the starting state instantly")

        brain.clock.advance(minutes=30)
        # No further input or reminder between the decision and this tick.
        tick = await brain.heartbeat_tick(SCOPE, commit_proactive_send=False)
        decision = tick["effective_decision"]
        after = await preview_respite(brain, SCOPE)
        if after.turn != plan.before.turn or await commitment(brain, journals) != original:
            raise RuntimeError("Dialogue or commitment changed during the observation window")
        await stimulus(brain, "backstage", SECOND)
        new = await preview_respite(brain, SCOPE)
        if new.pressure <= after.pressure or await commitment(brain, journals) != original:
            raise RuntimeError("The second event must add pressure without revising the promise")

        return {
            "choice": choice,
            "initial_pressure": round(current.pressure, 6),
            "at_30_min": {
                "pressure": round(after.pressure, 6),
                "cognitive": round(after.cognitive, 6),
                "pause_still_active": after.active,
                "silence_reason": tick["silence_reason"],
                "heartbeat_action": decision["action"],
                "heartbeat_reason": decision["reason"],
            },
            "pressure_after_new_event": round(new.pressure, 6),
            "promise": original.status,
        }


async def trial(actor, *, rotation=0, update="") -> dict:
    """Run a single isolated trial with a caller-supplied async prompt -> JSON string function."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "trial.db"
        journals, original = await seed(path)
        return await branch(path, journals, original, actor, rotation=rotation, update=update)


def scripted(**reply):
    async def actor(_prompt):
        return json.dumps(reply, ensure_ascii=False)

    return actor


async def replay():
    actors = {
        "continue": scripted(action="continue"),
        "switch": scripted(action="switch", method="Посмотрю расписание репетиций."),
        "walk": scripted(action="pause", minutes=30, method="Прогуляюсь вдоль канала."),
        "draw": scripted(action="pause", minutes=30, method="Нарисую вид из окна."),
        "abstain": scripted(action="abstain"),
    }
    with TemporaryDirectory() as directory:
        base = Path(directory) / "seed.db"
        journals, original = await seed(base)
        rows = {}
        for label, actor in actors.items():
            path = base.with_name(f"{label}.db")
            copyfile(base, path)
            rows[label] = await branch(path, journals, original, actor)
        if rows["continue"]["at_30_min"] != rows["switch"]["at_30_min"]:
            raise RuntimeError("Changing activities erroneously started a break")
        if rows["walk"] != rows["draw"]:
            raise RuntimeError("The method description affected recovery")
        return {"source": "scripted", "branches": rows}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2))
