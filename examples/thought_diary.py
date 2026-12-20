"""Replay three separately rated synthetic diaries, preserving all five prefixes."""
from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from thought_interest import AT, AUTHOR, FUTURES, SCOPE, prepare, sample, world

from kristina_brain import Appraisal, MemorySource
from kristina_brain.appraisal import ALLOWED_REACTIONS

DATA = Path(__file__).resolve().parents[1] / "docs" / "experiments"


def load(name):
    return json.loads((DATA / f"2026-12-20-thought-{name}.json").read_text(encoding="utf-8"))


def restore(seed, answers):
    indices = list(range(15))
    Random(int(seed)).shuffle(indices)
    ordered = [""] * 15
    for index, code in zip(indices, answers, strict=True):
        if code not in ALLOWED_REACTIONS:
            raise ValueError(code)
        ordered[index] = code
    return ordered


async def prefix(path, scenes, reactions, length):
    # Each prefix ends one day before the same clock time. The earlier
    # experimental reads and scenarios never enter later journals.
    async with world(path, AT - timedelta(days=length)) as brain:
        for day, lines in enumerate(scenes[:length]):
            for i, (key, words) in enumerate(zip(FUTURES, lines, strict=True)):
                at = AT - timedelta(days=length-day) + timedelta(minutes=i)
                brain.clock.set_utc(at)
                event = f"scene{day}.{key}"
                code = reactions[day*3+i]
                response = await brain.ingest_message(
                    scope_id=SCOPE, event_id=event, user_input=words, memory_cues=["topic." + key],
                    explicit_appraisal=Appraisal(code, 0.5, words, "keep", "", ""),
                )
                if not response["event_applied"] or response["scheduled_intention_id"]:
                    raise AssertionError("missing observation or unexpected job")
                await brain.record_memory_source(SCOPE, source=MemorySource(
                    source_id=event, event_id=event, observer_id=AUTHOR, author_id="host",
                    channel="observation", kind="observed", occurred_at=at,
                ))
    await prepare(path, tuple(FUTURES))
    return await sample(path, 1001)


async def replay():
    scenes, ratings = load("scenes"), load("ratings")
    if len(scenes) != 5 or set(ratings) != {"931", "932", "933"}:
        raise ValueError("incomplete diary")
    results = {}
    with TemporaryDirectory() as directory:
        for code, answers in ratings.items():
            ordered = restore(code, answers)
            results[code] = []
            for length in range(1, 6):
                rows = await prefix(Path(directory) / f"{code}-{length}.db", scenes, ordered, length)
                first = rows[0]
                results[code].append({
                    "days": length, "curious_days": {o[0]: o[2] for o in first["options"]},
                    "first": first["path"][-1] if first["path"] else first["reason"],
                    "trajectory": rows,
                })
    return {"mode": "offline_replay_of_model_ratings", "profiles": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, indent=2))
