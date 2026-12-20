"""Unprompted observations on independent SQLite timelines.

Each run has one interrupted task, one fixed break and no actor or input after
the break starts. Outreach is evaluated without reserving a send. Repeated
ticks within a run are observations of the same trajectory.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import START
from future_self import CASE, choose, inputs
from initiative_controls import goal_setup, reminder_setup
from recovery_choice import AT, FIRST, SCOPE, commitment, stimulus
from return_to_work import OPENING, TITLE

from kristina_brain import AI_COMPANION_PACK, AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.initiative import observe_tick, start_window, summarize
from kristina_brain.respite import choose_respite, preview_respite

PROFILE = replace(
    AI_COMPANION_PACK, persona_id="kristina_affection", display_name="Кристина", language="ru",
    proactive_threshold=0.48, enable_slow_modes_in_decisions=True, adaptive_learning=False,
    memory_routing=True, homeostasis_in_decisions=True, daytime_recovery=True, voluntary_return=True,
)
MINUTES = (29, *range(30, 91, 5))
NEUTRAL = ("Календарь цветов", "В середине марта раскрываются первые крокусы.")


async def theatre_scene(brain):
    journals = inputs(CASE, {}, {})
    minute = int((AT - START).total_seconds() // 60) - 1
    await choose(brain, CASE, journals["writings"], journals["pledges"], "fixed", "season", minute)
    brain.clock.set_utc(AT)
    await stimulus(brain, "flood", FIRST)
    return journals, await commitment(brain, journals)


async def schedule(brain, scope, draft):
    return await brain.intentions.schedule(
        scope_id=scope, source_event_id=draft.artifact_id, kind="writing",
        topic=f"Второй абзац рассказа «{draft.title}»", ttl_minutes=120,
        plan={"artifact_id": draft.artifact_id},
    )


async def trial(*, theatre: bool, loaded: bool, threshold: float = 0.48, setup=None) -> dict:
    """An optional setup can prepare a different control before the pause."""
    with TemporaryDirectory() as directory:
        profile = replace(PROFILE, proactive_threshold=threshold)
        brain = BrainEngine(
            AsyncSQLiteStateStore(Path(directory) / "window.db"), profile=profile, clock=FixedClock(AT),
        )
        await brain.start()
        try:
            scene = await theatre_scene(brain) if theatre else None
            title, opening = (TITLE, OPENING) if theatre else NEUTRAL
            draft = await brain.save_artifact(scope_id=SCOPE, artifact_id="story", title=title, excerpt=opening)
            task = await (schedule if setup is None else setup)(brain, SCOPE, draft)
            if task is None or brain.clock.now_utc() != AT:
                raise RuntimeError("Setup must leave a planned task at the fixed start time")
            # Match energy across scenes, including the neutral branch with no prior dialogue.
            state = await brain.homeostasis.load_state(SCOPE)
            state.energy.v_cognitive = 0.25 if loaded else 0.965
            await brain.homeostasis.save_state(SCOPE, state)
            before = await preview_respite(brain, SCOPE)
            await choose_respite(brain, SCOPE, before, minutes=30)
            window = await start_window(brain, SCOPE)
            baseline = await brain.store.get_proactive_schedule(SCOPE)
            rows = []
            for minute in MINUTES:
                brain.clock.set_utc(AT + timedelta(minutes=minute))
                row = await observe_tick(brain, window)
                if minute < 30 and row.attention != "suppressed":
                    raise RuntimeError("Automatic recall should be quiet during a break")
                rows.append(row)

            if await brain.store.get_proactive_schedule(SCOPE) != baseline or await brain.store.get_proactive_contact(SCOPE):
                raise RuntimeError("A passive observation reserved a send")
            if scene and await commitment(brain, scene[0]) != scene[1]:
                raise RuntimeError("The original promise changed")
            after = await preview_respite(brain, SCOPE)
            if before.turn != after.turn:
                raise RuntimeError("Unexpected dialogue during the passive experiment")
            return {
                "scene": "theatre" if theatre else "neutral",
                "control": setup.__name__ if setup else ("threshold" if threshold != 0.48 else "baseline"),
                "loaded": loaded, "outreach_threshold": threshold,
                "initial_energy": round(before.cognitive, 6), "final_energy": round(after.cognitive, 6),
                "initial_pressure": round(before.pressure, 6), "final_pressure": round(after.pressure, 6),
                "promise": scene[1].status if scene else None,
                "still_planned": await brain.store.planned_intention(SCOPE) == task,
                "unchanged": await brain.get_artifacts(SCOPE) == [draft],
                "observations": summarize(rows),
            }
        finally:
            await brain.shutdown()


async def replay() -> dict:
    return {
        "mode": "offline_heartbeat_only", "producer": None,
        "profile": PROFILE.persona_id, "start_utc": AT.isoformat(), "break_minutes": 30,
        "minutes_since_start": list(MINUTES),
        "runs": [
            await trial(theatre=theatre, loaded=loaded, threshold=threshold)
            for threshold in (PROFILE.proactive_threshold, 0.05)
            for theatre in (True, False) for loaded in (False, True)
        ] + [
            await trial(theatre=False, loaded=loaded, setup=setup)
            for setup in (goal_setup, reminder_setup) for loaded in (False, True)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2, ensure_ascii=False))
