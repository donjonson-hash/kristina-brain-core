"""Paired fixed-clock replays. No user input, fresh ratings or live calls after rest."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from itertools import product
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from affect_cards import KEYS, SEEDS
from image_affect_probe import ratings
from novel_imagery import AT, AUTHOR, SCOPE, passive, prepare, render, scripted, world

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings

ARMS = ("off", "neutral", "unlabelled", "own", "joy", "curiosity", "maximum")


async def run(path, start, arm, block, codes):
    a, _, d = KEYS[start]
    seed = SEEDS[3 * a + d]
    trace = []
    async with world(path, AT) as brain:
        settings = Settings(seed=seed, value_imagery=True, image_feedback=arm != "off")
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            brain.clock.advance(minutes=30)
            for _ in range(5):
                frame = await cycle.observe()
                view = frame.imagination
                if (await cycle.observe() is not frame or frame.outreach == "message" or frame.reading.intention
                        or view.wish or await brain.store.list_intentions(SCOPE)):
                    raise AssertionError("side effect or repeated frame")
                if frame.thought_step == "ended":
                    reason = view.feedback.reason if view.feedback else view.interest.reason
                    brain.clock.advance(minutes=1)
                    if (await cycle.observe()).thought_step != "quiet":
                        raise AssertionError("restarted after stopping")
                    return {"path": trace, "stop": reason}
                if not view.composition or not view.composition.image:
                    raise AssertionError("unexpected missing scene")
                image = view.composition.image
                index = KEYS.index(tuple(int(s[1:]) for s in image.key))
                if not await view.is_current(brain, SCOPE, observer_id=AUTHOR):
                    raise AssertionError("stale")
                if not trace:
                    if index != start or view.feedback:
                        raise AssertionError("mismatched start")
                else:
                    fb = view.feedback
                    prior = KEYS[trace[-1][0]]
                    if (frame.thought_step != "develop" or fb.reason != "continue"
                            or tuple(int(s[1:]) for s in fb.parent) != prior
                            or index in {t[0] for t in trace}):
                        raise AssertionError("incorrect parent or duplicate")
                    changed = [i for i in range(3) if prior[i] != KEYS[index][i]]
                    if changed != [0 if fb.change == "activity" else 2]:
                        raise AssertionError("incorrect change")
                code = {"neutral": "n0", "joy": "j2", "curiosity": "c2", "maximum": "j3"}.get(
                    arm, codes[block, index, 0 if arm == "own" else 2]
                )

                async def judge(actual, expected=image, rating=code):
                    if actual is not expected:
                        raise AssertionError("unexpected substitution")
                    return Feeling.parse(rating)

                state = await cycle.appraise_image(frame, judge)
                if await cycle.image_state(frame) != state:
                    raise AssertionError("inconsistent state")
                trace.append([index, code, view.feedback.score if view.feedback else None])
                brain.clock.advance(minutes=1)
    raise AssertionError("no bounded stop")


async def replay():
    codes, _ = ratings()
    rows = []
    counts = {arm: Counter() for arm in ARMS}
    stops = {arm: Counter() for arm in ARMS}
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for p in range(3):
            await prepare(root / f"{p}.db", target=p)
        for start, block in product(range(27), range(2)):
            panel = {}
            for arm in ARMS if not block else ARMS[:4]:
                path = root / "trial.db"
                copyfile(root / f"{KEYS[start][1]}.db", path)
                trial = await run(path, start, arm, block, codes)
                panel[arm] = trial
                n = len(trial["path"])
                if n > 3 or (arm in ("off", "neutral") and n != 1):
                    raise AssertionError(trial)
                counts[arm][n] += 1
                stops[arm][trial["stop"]] += 1
            if panel["off"]["path"][0] != panel["unlabelled"]["path"][0]:
                raise AssertionError("different first response")
            if not block:
                if (panel["joy"]["path"][1][0] == panel["curiosity"]["path"][1][0]
                        or panel["maximum"]["stop"] != "limit"):
                    raise AssertionError("failed paired controls")
            rows.append(panel)
    return {"columns": ["scene", "appraisal", "preceding_score"], "lengths": counts, "stops": stops,
            "trials": sum(sum(v.values()) for v in counts.values()), "passive_commits": 0,
            "scenes": [render(key) for key in KEYS], "rows": rows}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, separators=(",", ":")))
