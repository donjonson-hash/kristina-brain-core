"""Matched private returns. Reuse frozen appraisals, never prompt about a return."""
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
from image_value_probe import SEEDS as PAIR_SEEDS
from image_value_probe import prepare as prepare_pair
from novel_imagery import AT, AUTHOR, SCOPE, passive, prepare, scripted, world

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings

DELAYS = (121, 180, 300)
SWAPS = (("j2", "n0"), ("n0", "j2"), ("j2", "j2"), (None, "j2"))


async def trial(base, seed, enabled, delay, *, start=None, series=None, feedback=False, assigned=None):
    path = base.parent / "trial.db"
    copyfile(base, path)
    images, codes = [], []
    config = Settings(seed=seed, value_imagery=True, image_feedback=feedback, affective_revisit=enabled)
    async with world(path, AT) as brain:
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=config)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            brain.clock.advance(minutes=30)
            for step in range(4):
                frame = await cycle.observe()
                view = frame.imagination
                if (not view or not frame.reading or frame.reading.intention or frame.work or view.wish
                        or frame.outreach == "message" or await brain.store.list_intentions(SCOPE)):
                    raise AssertionError("unexpected interruption or action")
                if frame.thought_step == "ended":
                    if not images or view.status != "quiet":
                        raise AssertionError("missing start or interrupted observation")
                    break
                image = view.composition.image
                images.append(image)
                if assigned is None:
                    scene = KEYS.index(tuple(int(s[1:]) for s in image.key))
                    if step == 0 and scene != start:
                        raise AssertionError("mismatched starting image")
                    code = series[scene]
                else:
                    code = assigned[step]
                codes.append(code)
                if code:
                    async def judge(actual, original=image, answer=code):
                        if actual is not original:
                            raise AssertionError("wrong appraisal target")
                        return Feeling.parse(answer)

                    await cycle.appraise_image(frame, judge)
                last = frame.at
                brain.clock.advance(minutes=1)
            else:
                raise AssertionError("chain did not end")

            brain.clock.set_utc(last + timedelta(minutes=delay))
            frame = await cycle.observe()
            result = frame.revisit
            if (not result or result.status not in ("returned", "tie", "weak") or len(result.options) != len(images)
                    or frame.reading or frame.work or frame.outreach or frame.imagination or frame.assessment
                    or await brain.store.list_intentions(SCOPE) or await cycle.observe() is not frame):
                raise AssertionError("incomplete comparison or unexpected side effect")
            effects = {part.created_at: part.delta["happiness"] for part in await cycle.image_contributions(frame)}
            if len(effects) != sum(c is not None for c in codes):
                raise AssertionError("reappraisal or missing appraisal")
            joy = [max(0.0, effects[o.created_at]) if o.created_at in effects else None for o in result.options]
            if [o.joy for o in result.options] != (joy if enabled else [None] * len(images)):
                raise AssertionError("misattributed contribution")
            if start is not None and any(any(o.links) for o in result.options):
                raise AssertionError("historical support in primary sample")
            selected = None
            if result.status == "returned":
                selected, = [i for i, im in enumerate(images) if result.image is im]
                if (result.basis != "affect" or result.variation is not None or result.image.origin != "imagination"
                        or result.created_at != result.options[selected].created_at
                        or not await result.is_current(brain, SCOPE, observer_id=AUTHOR)):
                    raise AssertionError("not the original private image")
                brain.clock.advance(minutes=1)
                if (await cycle.observe()).revisit.status != "spent":
                    raise AssertionError("repeat return")
            elif result.image or result.basis:
                raise AssertionError("selection without a return")
            return {"keys": [im.key for im in images], "codes": codes, "joy": joy, "capacity": result.capacity,
                    "history": [o.score for o in result.options], "status": result.status, "selected": selected}


async def controls(root):
    for arm in ("none", "all"):
        await prepare_pair(root / f"{arm}.db", arm)
    rows = []
    for seed in PAIR_SEEDS:
        panel = [await trial(root / "none.db", seed, True, 180, assigned=codes) for codes in SWAPS]
        if (any(p["keys"] != panel[0]["keys"] or len(p["keys"]) != 2 or any(p["history"]) for p in panel)
                or [p["selected"] for p in panel] != [0, 1, None, 1] or panel[2]["status"] != "tie"):
            raise AssertionError(panel)
        tied = await trial(root / "all.db", seed, True, 180, assigned=SWAPS[0])
        if tied["status"] != "tie" or tied["keys"] != panel[0]["keys"] or not all(tied["history"]):
            raise AssertionError("historical tie overridden")
        rows.append({"seed": seed, "keys": panel[0]["keys"], "choices": [p["selected"] for p in panel],
                     "history_tie": tied["status"]})
    return rows


async def replay():
    codes, _ = ratings()
    rows, summary = [], {}
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for place in range(3):
            await prepare(root / f"{place}.db", target=place)
        for feedback in (False, True):
            totals = {age: Counter() for age in DELAYS}
            summary["chain" if feedback else "single"] = totals
            for start, block in product(range(27), range(2)):
                a, p, d = KEYS[start]
                series = [codes[block, i, 2] for i in range(27)]
                row = {"chain_enabled": feedback, "start": start, "block": block, "checks": {}}
                for age in DELAYS:
                    off, on = [await trial(root / f"{p}.db", SEEDS[3*a+d], mode, age, start=start,
                                           series=series, feedback=feedback) for mode in (False, True)]
                    if (off["status"] != "weak" or any(off[k] != on[k] for k in
                            ("keys", "codes", "joy", "capacity", "history"))):
                        raise AssertionError("unmatched pair")
                    path = [KEYS.index(tuple(int(s[1:]) for s in key)) for key in on["keys"]]
                    if row.setdefault("path", path) != path or (not feedback and len(path) != 1):
                        raise AssertionError("different chain across delays")
                    row["codes"] = on["codes"]
                    row["checks"][age] = [off["status"], on["status"], on["selected"], on["joy"]]
                    totals[age][on["status"]] += 1
                rows.append(row)
        swaps = await controls(root)
    return {"delays_from_last": DELAYS, "summary": summary, "rows": rows, "assignments": SWAPS,
            "controls": swaps, "trials": len(rows)*len(DELAYS)*2 + len(swaps)*(len(SWAPS)+1)}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, separators=(",", ":")))
