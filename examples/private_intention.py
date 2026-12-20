"""Replay #87 with a private, non-executable intention and a minute clock."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from initiative_after_rest import AT, NEUTRAL, PROFILE, SCOPE, schedule
from initiative_controls import goal_setup, reminder_setup
from internal_impulse import MINUTES, SCENES, seed

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.private_intention import DWELL, _option, begin_deliberation
from kristina_brain.respite import choose_respite, preview_respite

GRID = range(-1, 121)
REFERENCE = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-20-impulse.json"


async def observe(brain, pause):
    session = await begin_deliberation(brain, pause, observer_id="writer")
    changes, samples, trajectory = [], [], []
    previous = None
    for minute in GRID:
        brain.clock.set_utc(pause.until + timedelta(minutes=minute))
        row = await session.observe(brain)
        view, plan = row.impulse, row.intention
        if (view.at != brain.clock.now_utc() or view.status == "stale" or row.status == "stale"
                or (view.status == "resting") != (minute < 0)):
            raise RuntimeError("unexpected boundary or interruption")
        trajectory.append((view, row.status, plan))
        if minute in MINUTES:
            scores = {c.expectation_id: round(c.strength, 5) for c in view.candidates}
            samples.append([view.focus or view.status, scores.get("stage", 0), scores.get("garden", 0)])
        state = [view.focus or view.status, row.status, plan.expectation_id if plan else None,
                 plan.operation if plan else None]
        if state != previous:
            changes.append([minute, *state])
            previous = state
    return changes, samples, trajectory


async def trial(scene, energy, job):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "trial.db"
        brain = BrainEngine(AsyncSQLiteStateStore(path), profile=PROFILE, clock=FixedClock(AT))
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
            pause = await choose_respite(brain, SCOPE, await preview_respite(brain, SCOPE), minutes=30)
            if len(await brain.store.list_intentions(SCOPE)) != int(job):
                raise RuntimeError("unmatched task count")
            # Keep the same independent connection for both reads. This covers the whole
            # store, including commits that might have been undone by another commit.
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                version = db.execute("PRAGMA data_version").fetchone()
                changes, samples, trajectory = await observe(brain, pause)
                if db.execute("PRAGMA data_version").fetchone() != version:
                    raise RuntimeError("a passive observation changed the database")
            return {"scene": scene, "energy": energy, "job": job, "changes": changes}, samples, trajectory
        finally:
            await brain.shutdown()


def summarize(runs):
    def retained(change):
        _, focus, status, target, _ = change
        return status == "held" and focus != target

    paths = [run["changes"] for run in runs]
    events = [change for path in paths for change in path]
    return {
        "trajectories": len(paths),
        "readings": len(paths) * len(GRID),
        "with_focus": sum(any(c[1] in ("stage", "garden") for c in path) for path in paths),
        "with_intention": sum(any(c[3] is not None for c in path) for path in paths),
        "immediate_focus_adoptions": sum(
            c[1] in ("stage", "garden") and (i == 0 or c[1] != path[i - 1][1])
            for path in paths for i, c in enumerate(path)
        ),
        "paths_holding_without_focus": sum(any(map(retained, path)) for path in paths),
        "paths_releasing": sum(any(c[2] == "released" for c in path) for path in paths),
        "formed": sum(c[2] == "formed" for c in events),
        "held_without_focus_episodes": sum(
            retained(c) and (i == 0 or not retained(path[i - 1]))
            for path in paths for i, c in enumerate(path)
        ),
        "held_without_focus_minutes": sum(
            (path[i + 1][0] if i + 1 < len(path) else GRID.stop) - c[0]
            for path in paths for i, c in enumerate(path) if retained(c)
        ),
        "released": sum(c[2] == "released" for c in events),
        "sqlite_changes": 0,
    }


def sensitivity(trajectory):
    """Post-hoc first adoption only. No grace or switch before the first adoption."""
    def first(floor):
        previous = None
        since = None
        for minute, (view, _, _) in zip(GRID, trajectory, strict=True):
            option = _option(view, capacity_floor=floor)
            if previous != option:
                previous, since = option, view.at
            if option is not None and view.at - since >= DWELL:
                return minute
        return None

    focused = [view.energy * max(0, 1 - view.pressure) for view, _, _ in trajectory if view.focus]
    actual = next((m for m, (_, status, _) in zip(GRID, trajectory, strict=True) if status == "formed"), None)
    if first(0.65) != actual:
        raise RuntimeError("sensitivity check disagrees with the primary run")
    return {
        "focused_capacity_range": [round(min(focused), 5), round(max(focused), 5)] if focused else None,
        "post_hoc_first_minute_by_floor": {f"{floor:.2f}": first(floor) for floor in (0.45, 0.50, 0.55, 0.60, 0.65)},
    }


async def replay():
    baseline = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if baseline["minutes_after_pause"] != list(MINUTES):
        raise RuntimeError("different baseline clock")
    runs, pairs, checked = [], {}, 0
    for item in baseline["runs"]:
        scene, energy, job = item["scene"], item["energy"], item["job"]
        run, samples, trajectory = await trial(scene, energy, job)
        if samples != item["samples"]:
            raise RuntimeError(f"impulse drift in {scene}, {energy}, job={job}")
        checked += len(samples)
        if scene not in ("goal", "reminder"):
            pair = pairs.setdefault((scene, energy), {})
            if job in pair:
                raise RuntimeError("duplicate arm")
            pair[job] = trajectory
        runs.append(run)
    if len(pairs) != 18 or checked != 494 or len(runs) != 38:
        raise RuntimeError("incomplete baseline")
    for pair in pairs.values():
        if pair[False] != pair[True]:
            raise RuntimeError("the writing task changed an observation")
    probes = []
    for energy in (0.60, 0.48):
        for scene in ("concern", "uncertain"):
            probe, _, trajectory = await trial(scene, energy, False)
            probes.append({**probe, **sensitivity(trajectory)})
    return {
        "minutes_after_pause": [GRID.start, GRID.stop - 1], "step_minutes": 1,
        "change_columns": ["minute", "focus_or_status", "status", "target", "operation"],
        "matched_samples": checked, "matched_pairs": len(pairs),
        "baseline": summarize(runs), "intermediate_energy": summarize(probes),
        "runs": runs, "probes": probes,
    }


if __name__ == "__main__":
    data = asyncio.run(replay())
    original, controls = data.pop("runs"), data.pop("probes")
    print(json.dumps(data, indent=2)[:-2] + ',\n  "runs": [')
    print(",\n".join("    " + json.dumps(run) for run in original))
    print('  ],\n  "probes": [')
    print(",\n".join("    " + json.dumps(run) for run in controls))
    print("  ]\n}")
