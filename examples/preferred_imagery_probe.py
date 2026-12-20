"""Paired private runs. A held-out place cannot contribute a training appraisal."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from affect_cards import KEYS
from image_affect_probe import ratings
from scene_preferences_probe import key, train
from topic_choice_probe import AT, AUTHOR, SCOPE, SITES, passive, prepare, scripted, world

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings
from kristina_brain.private_loop import start
from kristina_brain.scene_preferences import open_study

ARMS = ("off", "learned", "rotated")
SEEDS = range(1001, 1193)


async def learn(path, site, codes):
    checkpoints, winners = {}, {}
    async with world(path, AT) as brain:
        with passive(path):
            for name, rotation in (("learned", None), ("rotated", 2)):
                study = await open_study(brain, SCOPE, observer_id=AUTHOR)
                omit = {im.key for im in study.images if key(im)[1] == site}
                await train(study, codes, omit=omit, rotation=rotation)
                pref = study.preference("detail")
                if len(omit) != 9 or pref.contexts != 6 or pref.selected is None:
                    raise AssertionError("no supported preference on the other two sites")
                winners[name] = int(pref.selected[1:])
                checkpoints[name] = study.checkpoint()
    if winners["rotated"] != (winners["learned"] + 1) % 3:
        raise AssertionError("rotation did not move the preference")
    checkpoints["off"] = checkpoints["learned"]
    return checkpoints, winners


async def sample(base, site, seed, block, arm, checkpoint, codes, *, quiet=False):
    path = base.with_name("copy.db")
    copyfile(base, path)
    seen = []

    async def judge(image):
        # This callback runs after composition. It cannot select a place, activity or detail.
        scene = key(image)
        a, p, d = scene
        if (p != site or image.origin != "imagination" or image.place.source_id != f"site.{p}"
                or image.activity.source_id != f"act.{a}" or image.detail.source_id != f"sense.{d}"):
            raise AssertionError("wrong place or source")
        code = codes[block, KEYS.index(scene), 2]
        seen.append((a, d, code))
        return Feeling.parse(code)

    async with world(path, AT) as brain:
        study = await open_study(brain, SCOPE, observer_id=AUTHOR, checkpoint=checkpoint)
        settings = Settings(seed=seed, timed_revisit=True, detail_study=None if arm == "off" else study)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            run = start(cycle, minutes=180, judge=judge)
            status = await run.task
            events = run.events
            if (await brain.store.list_intentions(SCOPE) or study.checkpoint() != checkpoint
                    or [t.minute for t in events] != list(range(1, len(events)+1))):
                raise AssertionError("side effect or discontinuity")
    if quiet:
        if status != "quiet" or seen or events[-1].interest_reason != "tie":
            raise AssertionError("a detail forced a topic")
        return None
    (activity, detail, code), = seen
    formed, = [t for t in events if t.kind == "formed"]
    returned = [t for t in events if t.kind == "returned"]
    if formed.minute != 30 or formed.image != 0 or len(returned) > 1:
        raise AssertionError("unexpected image timeline")
    if returned:
        item, = returned
        if (item.image != 0 or item.basis != "affect" or status != "spent"
                or item.minute <= formed.minute+120 or events[-1].minute != item.minute+1):
            raise AssertionError("unexpected return")
    elif status != "elapsed" or len(events) != 180:
        raise AssertionError("incomplete observation")
    return activity, detail, code, returned[0].minute if returned else None


async def group(root, spec):
    site, base, checkpoints, winners, seeds = spec
    local = root / "base.db"
    copyfile(base, local)
    codes, _ = ratings()
    rows = []
    for seed in seeds:
        parts = []
        for block in range(2):
            arms = [await sample(local, site, seed, block, arm, checkpoints[arm], codes) for arm in ARMS]
            if len({entry[0] for entry in arms}) != 1:
                raise AssertionError("activity changed")
            for i, arm in enumerate(ARMS[1:], 1):
                if arms[i][1] == arms[0][1]:
                    if arms[i] != arms[0]:
                        raise AssertionError("identical scenes diverged")
                elif arms[i][1] != winners[arm]:
                    raise AssertionError("unrelated substitution")
            parts.append(arms)
        if [r[:2] for r in parts[0]] != [r[:2] for r in parts[1]]:
            raise AssertionError("a subsequent rating leaked into formation")
        rows.append([site, seed, parts[0][0][0], *[
            [first[1], first[2], first[3], second[2], second[3]]
            for first, second in zip(*parts, strict=True)
        ]])
    return rows


def execute(spec):
    with TemporaryDirectory() as folder:
        return asyncio.run(group(Path(folder), spec))


async def setup(root):
    specs, targets = [], []
    codes, _ = ratings()
    quiet = root / "quiet.db"
    await prepare(quiet, (12, 12, 12), SITES, SITES)
    for site in SITES:
        base = root / f"site{site}.db"
        await prepare(base, tuple(12 if i == site else 0 for i in SITES), SITES, SITES)
        checkpoints, winners = await learn(base, site, codes)
        targets.append(winners)
        neutral, _ = await learn(quiet, site, codes)
        for arm in ARMS:
            await sample(quiet, site, SEEDS[site], 0, arm, neutral[arm], codes, quiet=True)
        seeds = SEEDS[site::3]
        for i in range(0, len(seeds), 4):
            specs.append((site, base, checkpoints, winners, seeds[i:i+4]))
    return specs, targets


def replay(root):
    specs, targets = asyncio.run(setup(root))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = sorted([row for batch in pool.map(execute, specs) for row in batch], key=lambda r: r[1])
    if [row[1] for row in rows] != list(SEEDS):
        raise AssertionError("missing comparison")
    summary = {}
    for i, arm in enumerate(ARMS, 3):
        counts = Counter(row[i][0] for row in rows)
        summary[arm] = {
            "details": [counts[n] for n in SITES],
            "changed": sum(row[i][0] != row[3][0] for row in rows),
            "returns_by_block": [sum(row[i][j] is not None for row in rows) for j in (2, 4)],
        }
    return {"targets_by_site": targets, "quiet_runs": len(SITES)*len(ARMS),
            "summary": summary, "columns": ["site", "seed", "activity", *ARMS],
            "arm_columns": ["detail", "rating_0", "return_0", "rating_1", "return_1"], "rows": rows}


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(replay(Path(directory)), separators=(",", ":")))
