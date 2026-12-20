"""Matched isolated trajectories. All dialogue and expectations precede the pause."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from initiative_after_rest import AT, NEUTRAL, PROFILE, SCOPE, schedule
from initiative_controls import goal_setup, reminder_setup

from kristina_brain import Appraisal, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.impulse import begin_watch, preview_impulse
from kristina_brain.initiative import inspect_window, start_window, summarize
from kristina_brain.respite import choose_respite, preview_respite

MINUTES = (-1, 0, 3, 8, 12, 16, 19, 24, 32, 45, 60, 90, 120)
SCENES = ("memory_only", "concern", "uncertain", "both", "unmarked", "low_curiosity", "old", "tie")


async def seed(brain, scene):
    for key, words in (("stage", "Сцену затопило."), ("garden", "Во дворе появились первые бутоны.")):
        reaction = "concern" if key == "stage" and scene != "tie" else "neutral"
        turn = await brain.ingest_message(
            scope_id=SCOPE, event_id=key, user_input=words,
            explicit_appraisal=Appraisal(reaction, 0.75, words, "keep", key, ""),
        )
        if not turn["event_applied"]:
            raise RuntimeError("expected a new observation")
        record = await brain.record_memory_source(SCOPE, source=MemorySource(
            source_id=f"source.{key}", event_id=key, observer_id="writer", author_id="visitor",
            channel="observation", kind="observed",
            occurred_at=AT - timedelta(hours=24 if scene == "old" else 0),
        ))
        if scene == "unmarked" and key == "stage":
            await brain.interpret_memory(SCOPE, interpretation=MemoryInterpretation(
                source_id="source.stage", source_revision=record["source"]["revision"],
                zone="emotional", interpretation_id="withdraw.stage", meaning_id=None, expected_version=1,
            ))
        if (scene in ("both", "tie", "old", "unmarked") or (key == "stage" and scene == "concern")
                or (key == "garden" and scene in ("uncertain", "low_curiosity"))):
            await brain.open_expectation(
                SCOPE, expectation_id=key, source_event_id=key, key=key,
                prediction=0.95 if key == "stage" and scene != "tie" else 0.5,
            )
    fast = await brain.store.load_fast_state(SCOPE)
    fast["state"]["curiosity"] = 0.05 if scene == "low_curiosity" else 0.75
    await brain.store.save_fast_state_atomic(SCOPE, fast)


async def trial(scene, energy, job):
    with TemporaryDirectory() as directory:
        brain = BrainEngine(AsyncSQLiteStateStore(Path(directory) / "trial.db"), profile=PROFILE, clock=FixedClock(AT))
        await brain.start()
        try:
            if scene in SCENES:
                await seed(brain, scene)
            draft = await brain.save_artifact(
                scope_id=SCOPE, artifact_id="story", title=NEUTRAL[0], excerpt=NEUTRAL[1],
            )
            if job:
                setup = {"goal": goal_setup, "reminder": reminder_setup}.get(scene, schedule)
                if await setup(brain, SCOPE, draft) is None:
                    raise RuntimeError("missing task")
            state = await brain.homeostasis.load_state(SCOPE)
            state.energy.v_cognitive = energy
            await brain.homeostasis.save_state(SCOPE, state)
            await choose_respite(brain, SCOPE, await preview_respite(brain, SCOPE), minutes=30)
            watch = await begin_watch(brain, SCOPE, observer_id="writer")
            window = await start_window(brain, SCOPE) if job else None
            before = await brain.store.list_intentions(SCOPE)
            schedule_before = await brain.store.get_proactive_schedule(SCOPE)
            if len(before) != int(job):
                raise RuntimeError("unmatched task count")
            rows, checks = [], []
            for minute in MINUTES:
                brain.clock.set_utc(watch.until + timedelta(minutes=minute))
                view = await preview_impulse(brain, watch)
                if view.status == "stale" or (view.status == "resting") != (minute < 0):
                    raise RuntimeError("unexpected observation boundary")
                scores = {c.expectation_id: round(c.strength, 5) for c in view.candidates}
                rows.append([view.focus or view.status, scores.get("stage", 0), scores.get("garden", 0)])
                if window:
                    checks.append(await inspect_window(brain, window))
            if (await brain.store.list_intentions(SCOPE) != before or await brain.get_artifacts(SCOPE) != [draft]
                    or await brain.store.get_proactive_schedule(SCOPE) != schedule_before
                    or await brain.store.get_proactive_contact(SCOPE)):
                raise RuntimeError("a passive projection changed work or contact")
            if window:
                report = summarize(checks)
                if (report["claimed"] or report["verified_work"] or report["initiative"]
                        or report["interrupted"] or report["status"] != Counter(
                        "pending" if row.at < window.task.due_at else "expired" for row in checks if row.at >= watch.until
                    )):
                    raise RuntimeError("unexpected job or dialogue transition")
            return {"scene": scene, "energy": energy, "job": job, "samples": rows}
        finally:
            await brain.shutdown()


async def replay():
    runs = []
    for scene in (*SCENES, "empty"):
        for energy in (0.965, 0.25):
            pair = [await trial(scene, energy, job) for job in (False, True)]
            if pair[0]["samples"] != pair[1]["samples"]:
                raise RuntimeError("a job changed the projection")
            runs.extend(pair)
    for scene in ("goal", "reminder"):
        runs.append(await trial(scene, 0.965, True))
    return {
        "profile": PROFILE.persona_id, "start_utc": AT.isoformat(), "pause_minutes": 30,
        "minutes_after_pause": list(MINUTES), "columns": ["focus_or_status", "stage_strength", "garden_strength"],
        "matched_pairs": 2 * (len(SCENES) + 1), "job_or_contact_changes": 0, "runs": runs,
    }


if __name__ == "__main__":
    data = asyncio.run(replay())
    runs = data.pop("runs")
    print(json.dumps(data, indent=2)[:-2] + ',\n  "runs": [')
    print(",\n".join("    " + json.dumps(run) for run in runs))
    print("  ]\n}")
