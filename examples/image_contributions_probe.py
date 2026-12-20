"""Measure the first private reaction with or without subsequent images, at equal ages."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import timedelta
from itertools import product
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from affect_cards import KEYS, SEEDS
from image_affect_probe import ratings
from novel_imagery import AT, AUTHOR, SCOPE, passive, prepare, scripted, world

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings

ARMS = ("feedback", "off", "neutral", "unrated")
AGES = (1, 60, 180)


async def measure(cycle, frame, accepted):
    effects = await cycle.image_contributions(frame)
    if [(effect.created_at, effect.feeling) for effect in effects] != accepted:
        raise AssertionError("lost or spurious appraisal")
    if effects != await cycle.image_contributions(frame) or await cycle.observe() is not frame:
        raise AssertionError("reading changed the scene")
    state = await cycle.image_state(frame)
    if len(effects) <= 1 and (effects[0].delta if effects else dict.fromkeys(state.delta, 0.0)) != state.delta:
        raise AssertionError("single response disagrees with the no-appraisal control")
    if any(effect.delta["loneliness"] for effect in effects):
        raise AssertionError("treated as social contact")
    return [{k: v for k, v in effect.delta.items() if v} for effect in effects]


async def sample(path, index, block, arm, codes):
    a, _, d = KEYS[index]
    settings = Settings(seed=SEEDS[3 * a + d], value_imagery=True, image_feedback=arm != "off")
    accepted, scenes, readings = [], [], {}
    async with world(path, AT) as brain:
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        start = AT + timedelta(minutes=30)
        with passive(path):
            for age in range(4):
                brain.clock.set_utc(start + timedelta(minutes=age))
                frame = await cycle.observe()
                view = frame.imagination
                if (not view or not frame.reading or frame.reading.intention or frame.work or view.wish
                        or frame.outreach == "message" or await brain.store.list_intentions(SCOPE)):
                    raise AssertionError("interrupted or actionable trial")
                if age == 1:
                    # Compare the first pulse before asking for any further assessment.
                    readings[age] = await measure(cycle, frame, accepted)
                if frame.thought_step == "ended":
                    stop = view.feedback.reason if view.feedback else view.interest.reason
                    if stop not in ("weak", "limit", "material", "exhausted", "insufficient"):
                        raise AssertionError(stop)
                    break
                image = view.composition.image
                scene = KEYS.index(tuple(int(s[1:]) for s in image.key))
                if (not age and scene != index) or image.origin != "imagination":
                    raise AssertionError("mismatched scene")
                code = {"unrated": None, "neutral": "n0"}.get(arm, codes[block, scene, 2])
                scenes.append([scene, code])
                if code is not None:
                    async def judge(actual, expected=image, answer=code):
                        if actual is not expected:
                            raise AssertionError("wrong image")
                        return Feeling.parse(answer)

                    await cycle.appraise_image(frame, judge)
                    accepted.append((frame.at, Feeling.parse(code)))
            else:
                raise AssertionError("missing stop")
            for age in AGES[1:]:
                brain.clock.set_utc(start + timedelta(minutes=age))
                frame = await cycle.observe()
                if (not frame.revisit or frame.revisit.status != ("waiting" if age == 60 else "weak")
                        or frame.imagination or frame.reading or frame.outreach or frame.work
                        or await brain.store.list_intentions(SCOPE)):
                    raise AssertionError("unexpected return, interruption or action")
                readings[age] = await measure(cycle, frame, accepted)
    return {"scenes": scenes, "stop": stop, "effects": readings}


async def replay():
    codes, _ = ratings()
    rows = []
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for p in range(3):
            await prepare(root / f"{p}.db", target=p)
        for index, block in product(range(len(KEYS)), range(2)):
            panel = {}
            for arm in ARMS:
                path = root / "trial.db"
                copyfile(root / f"{KEYS[index][1]}.db", path)
                panel[arm] = await sample(path, index, block, arm, codes)
            on, off = panel["feedback"], panel["off"]
            if on["scenes"][0] != off["scenes"][0] or on["effects"][1] != off["effects"][1]:
                raise AssertionError("unmatched initial response")
            if len(off["scenes"]) != 1 or (len(on["scenes"]) == 1 and on["effects"] != off["effects"]):
                raise AssertionError("feedback altered a solitary response")
            for age in AGES:
                if panel["neutral"]["effects"][age] != [{}] or panel["unrated"]["effects"][age] != []:
                    raise AssertionError("neutral and omitted ratings conflated")
            rows.append(panel)
    single = [r["feedback"] for r in rows if len(r["feedback"]["scenes"]) == 1]
    summary = {
        "trials": len(rows) * len(ARMS),
        "stops": {arm: Counter(r[arm]["stop"] for r in rows) for arm in ARMS},
        "single": len(single),
        "single_ratings": Counter(t["scenes"][0][1] for t in single),
        "single_nonzero": {age: sum(bool(t["effects"][age][0]) for t in single) for age in AGES},
    }
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, separators=(",", ":")))
