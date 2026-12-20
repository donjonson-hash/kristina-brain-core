"""One uninterrupted background episode per copy. Only synthetic scene numbers leave the sandbox."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import timedelta
from itertools import groupby
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from affect_cards import KEYS, SEEDS
from image_affect_probe import ratings
from novel_imagery import AT, AUTHOR, SCOPE, passive, prepare, scripted, world

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings
from kristina_brain.private_loop import start

MINUTES = 180


async def clock_only(clock, minutes):
    for _ in range(minutes):
        await asyncio.sleep(0)
        clock.advance(minutes=1)


def encode(events):
    rows = []
    for (kind, image, basis), group in groupby(events, lambda e: (e.kind, e.image, e.basis)):
        span = list(group)
        rows.append([span[0].minute, span[-1].minute, kind, image, basis])
    return rows


async def trial(base, row, ratings, *, watch=False):
    _, first, block, expected, codes, _, chosen, delay = row
    a, _, d = KEYS[first]
    settings = Settings(seed=SEEDS[3*a+d], timed_revisit=True, image_feedback=True)
    paths = [base.parent / name for name in ("active.db", "idle.db")]
    for path in paths:
        copyfile(base, path)
    seen = []

    async def judge(image):
        scene = KEYS.index(tuple(int(s[1:]) for s in image.key))
        code = ratings[block, scene, 2]
        seen.append((scene, code))
        return Feeling.parse(code)

    async with world(paths[0], AT) as brain, world(paths[1], AT) as idle:
        cycles = []
        for instance in (brain, idle):
            cycle = await instance.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
            await cycle.recover(scripted(action="pause", minutes=30))
            cycles.append(cycle)
        active, control = cycles
        with passive(paths[0]), passive(paths[1]):
            run = start(active, minutes=MINUTES, judge=judge, interval_seconds=0.001 if watch else 0)
            observed = []
            if watch:
                while not run.task.done():
                    snapshot = run.events
                    if snapshot and snapshot[-1].kind == "returned":
                        observed.append(snapshot[-1].minute)
                    await asyncio.sleep(0)
            # No observer calls on the primary runs. Only collect after task completion.
            await asyncio.wait([run.task])
            events = run.events
            status = await run.task
            await clock_only(idle.clock, len(events))
            if (brain.clock.now_utc() != idle.clock.now_utc() or idle.clock.now_utc() != AT + timedelta(minutes=len(events))
                    or control._images or control._pulses or control._last.status != "resting"
                    or await brain.store.list_intentions(SCOPE) or await idle.store.list_intentions(SCOPE)):
                raise AssertionError("control mismatch or side effect")
            if [e.minute for e in events] != list(range(1, len(events)+1)):
                raise AssertionError("missed tick")
            made = [e for e in events if e.kind in ("formed", "developed")]
            if (seen != list(zip(expected, codes, strict=True)) or [e.image for e in made] != list(range(len(expected)))
                    or made[0].minute != 30 or any(e.minute != 30+i for i, e in enumerate(made))):
                raise AssertionError("formation did not match the frozen trajectory")
            returns = [e for e in events if e.kind == "returned"]
            if chosen is None:
                if returns or status != "elapsed" or len(events) != MINUTES:
                    raise AssertionError("unexpected return or missing minutes")
            else:
                event, = returns
                if (event.image != chosen or event.basis != "affect" or event.minute != made[-1].minute + delay
                        or status != "spent" or len(events) != event.minute+1):
                    raise AssertionError("missed, delayed or repeated choice")
                if watch and set(observed) != {event.minute}:
                    raise AssertionError("no event before result collection")
            return {"start": first, "block": block, "ratings": seen, "ticks": len(events),
                    "stop": status, "journal": encode(events)}


async def replay():
    data = Path(__file__).resolve().parents[1] / "docs" / "experiments"
    previous = json.loads((data / "2026-12-20-image-timing.json").read_text(encoding="utf-8"))
    codes, _ = ratings()
    records, watched = [], []
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for p in range(3):
            await prepare(root / f"{p}.db", target=p)
        for row in previous["rows"]:
            if not row[0]:
                continue
            base = root / f"{KEYS[row[1]][1]}.db"
            record = await trial(base, row, codes)
            records.append(record)
            if row[1] in (9, 23, 26) and row[2] == 0:
                if record != await trial(base, row, codes, watch=True):
                    raise AssertionError("different journal under observation")
                watched.append(row[1])
    if len(records) != 54 or len(watched) != 3:
        raise AssertionError("incomplete experiment")
    return {"pairs": len(records), "minutes_per_arm": sum(r["ticks"] for r in records),
            "events": Counter(span[2] for r in records for span in r["journal"] if span[3] is not None),
            "ends": Counter(r["stop"] for r in records), "watched_repetitions": watched,
            "journal_columns": ["from", "through", "kind", "ordinal", "basis"], "runs": records}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), separators=(",", ":")))
