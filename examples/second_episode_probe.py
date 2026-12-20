"""Compare a single background episode with an optional second one on matched copies."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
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


def spans(events):
    rows = []
    for (kind, episode, image, basis), group in groupby(events, lambda e: (e.kind, e.episode, e.image, e.basis)):
        span = list(group)
        rows.append([span[0].minute, span[-1].minute, kind, episode, image, basis])
    return rows


async def sample(base, index, block, codes, *, enabled, curiosity=None, minutes=360):
    path = base.parent / "trial.db"
    copyfile(base, path)
    a, _, d = KEYS[index]
    settings = Settings(seed=SEEDS[3*a+d], timed_revisit=True, image_feedback=curiosity is None)
    seen = []

    async def judge(image):
        key = tuple(int(token[1:]) for token in image.key)
        scene = KEYS.index(key)
        if image.origin != "imagination" or scene in [i for i, _ in seen]:
            raise AssertionError("repeated scene or wrong origin")
        if (image.activity.source_id, image.place.source_id, image.detail.source_id) != (
                f"act.{key[0]}", f"site.{key[1]}", f"sense.{key[2]}"):
            raise AssertionError("unattributed combination")
        code = codes[block, scene, 2] if curiosity is None else "j2"
        seen.append([scene, code])
        return Feeling.parse(code)

    async with world(path, AT) as brain:
        if curiosity is not None:
            fast = await brain.store.load_fast_state(SCOPE)
            fast["state"]["curiosity"] = curiosity
            await brain.store.save_fast_state_atomic(SCOPE, fast)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            run = start(cycle, minutes=minutes, judge=judge, second_episode=enabled)
            status = await run.task
            events = run.events
            if (status not in ("elapsed", "spent") or await brain.store.list_intentions(SCOPE)
                    or not seen or seen[0][0] != index or (status == "elapsed" and len(events) != minutes)
                    or [e.minute for e in events] != list(range(1, len(events)+1))):
                raise AssertionError((status, seen, events[-1:]))
            made = [e for e in events if e.kind in ("formed", "developed")]
            if [e.image for e in made] != list(range(len(seen))):
                raise AssertionError("unrated or multiply rated image")
            for e in events:
                if e.kind == "returned" and (made[e.image].episode != e.episode or e.basis != "affect"):
                    raise AssertionError("carried an earlier return into a new episode")
            return events, seen


async def replay():
    data = Path(__file__).resolve().parents[1] / "docs" / "experiments"
    old = json.loads((data / "2026-12-20-private-loop.json").read_text(encoding="utf-8"))["runs"]
    codes, _ = ratings()
    runs, controls = [], []
    counts = Counter()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for p in range(3):
            await prepare(root / f"{p}.db", target=p)
        # Assign moderate joy to the same boat and hold feedback off to isolate readiness.
        for curiosity in (0.85, 0.50, 0.20):
            events, seen = await sample(root / "2.db", 26, 0, codes, enabled=True, curiosity=curiosity, minutes=210)
            controls.append([curiosity, seen, spans(events)])
        for row in old:
            first, block = row["start"], row["block"]
            base = root / f"{KEYS[first][1]}.db"
            (off, baseline), (on, seen) = [await sample(base, first, block, codes, enabled=flag)
                                           for flag in (False, True)]
            if (on[:len(off)] != off or seen[:len(baseline)] != baseline or baseline != row["ratings"]
                    or [s[:3]+s[4:] for s in spans(off[:row["ticks"]])] != row["journal"]):
                raise AssertionError("different first episode")
            starts = [e for e in on if e.episode == 2 and e.kind == "formed"]
            if off[-1].kind == "spent":
                counts["eligible"] += 1
                if starts:
                    second, = starts
                    if second.minute <= len(off)+1 or on[len(off)].kind != "between":
                        raise AssertionError("no gap before restart")
            elif starts or on != off:
                raise AssertionError("second episode before completion")
            counts.update(e.kind for e in on if e.episode == 2 and e.kind in ("formed", "developed", "returned", "spent"))
            runs.append({"start": first, "block": block, "control_ticks": len(off), "ratings": seen,
                         "journal": spans(on)})
    return {"pairs": len(runs), "counts": counts, "curiosity_controls": controls,
            "journal_columns": ["from", "through", "kind", "episode", "ordinal", "basis"], "runs": runs}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), separators=(",", ":")))
