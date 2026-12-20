"""A delayed read is not the time of the choice. All clocks and journals are isolated."""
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
from image_value_probe import prepare as pair_history
from novel_imagery import AT, AUTHOR, SCOPE, passive, prepare, scripted, world

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings

LAST = (300,)
SPARSE = (10, 120, 121, 133, 160, 300)
FREQUENT = (*range(120, 161), 300)
MINUTE = timedelta(minutes=1)


async def sample(base, seed, judge_code, *, chain=False, timed=True, polls=LAST, curiosity=None):
    path = base.parent / "trial.db"
    copyfile(base, path)
    settings = Settings(seed=seed, affective_revisit=True, timed_revisit=timed, image_feedback=chain)
    images, codes = [], []
    async with world(path, AT) as brain:
        if curiosity is not None:
            fast = await brain.store.load_fast_state(SCOPE)
            fast["state"]["curiosity"] = curiosity
            await brain.store.save_fast_state_atomic(SCOPE, fast)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            brain.clock.advance(minutes=30)
            for step in range(4):
                frame = await cycle.observe()
                view = frame.imagination
                if (not view or not frame.reading or frame.reading.intention or frame.work or view.wish
                        or frame.outreach == "message" or await brain.store.list_intentions(SCOPE)):
                    raise AssertionError("interrupted or actionable trial")
                if frame.thought_step == "ended":
                    if not images or view.status != "quiet":
                        raise AssertionError("missing or interrupted scene")
                    break
                image = view.composition.image
                images.append(image)
                code = judge_code(step, image)
                codes.append(code)

                async def judge(actual, expected=image, reply=code):
                    if actual is not expected:
                        raise AssertionError("wrong target")
                    return Feeling.parse(reply)

                await cycle.appraise_image(frame, judge)
                last = frame.at
                brain.clock.advance(minutes=1)
            else:
                raise AssertionError("unbounded continuation")
            previous = 0
            for age in polls:
                brain.clock.set_utc(last + age * MINUTE)
                frame = await cycle.observe()
                result = frame.revisit
                if (not result or frame.work or frame.reading or frame.outreach or frame.imagination
                        or result.status not in ("waiting", "weak", "tie", "returned")
                        or await cycle.observe() is not frame or await brain.store.list_intentions(SCOPE)):
                    raise AssertionError("invalid comparison")
                if result.status == "returned":
                    selected, = [i for i, im in enumerate(images) if im is result.image]
                    if (result.basis != "affect" or result.variation or not result.selected_at or not timed
                            or not await result.is_current(brain, SCOPE, observer_id=AUTHOR)):
                        raise AssertionError("invalid reference")
                    minute = (result.selected_at - last) // MINUTE
                    if not max(120, previous) < minute <= age:
                        raise AssertionError("backdated or future selection")
                    brain.clock.advance(minutes=1)
                    if (await cycle.observe()).revisit.status != "spent":
                        raise AssertionError("repeated return")
                    break
                if result.image or result.selected_at:
                    raise AssertionError("premature reference")
                previous = age
            else:
                selected = minute = None
            return {"keys": [im.key for im in images], "codes": codes, "status": result.status,
                    "choice": selected, "minute": minute, "read": age}


def index(key):
    return KEYS.index(tuple(int(s[1:]) for s in key))


async def controls(root):
    base = root / "park.db"
    await prepare(base, target=2)
    timing = []
    for curiosity, code in product((0.85, 0.50, 0.25), ("j1", "j2", "j3")):
        panel = [await sample(base, SEEDS[8], lambda step, image, c=code: c, polls=polls, curiosity=curiosity)
                 for polls in (FREQUENT, SPARSE, LAST)]
        if (any([index(k) for k in p["keys"]] != [26] for p in panel)
                or len({(p["minute"], p["choice"], p["status"]) for p in panel}) != 1):
            raise AssertionError(panel)
        timing.append([curiosity, code, panel[0]["minute"], [p["read"] for p in panel]])
    base = root / "bridge.db"
    await pair_history(base, "none")
    swaps = []
    for codes in (("j2", "n0"), ("n0", "j2"), ("j2", "j2")):
        swaps.append(await sample(base, 1001, lambda step, image, c=codes: c[step]))
    if (any(p["keys"] != swaps[0]["keys"] for p in swaps)
            or [p["choice"] for p in swaps] != [0, 1, None]):
        raise AssertionError(swaps)
    return timing, swaps


async def replay():
    codes, _ = ratings()
    data = Path(__file__).resolve().parents[1] / "docs" / "experiments"
    previous = json.loads((data / "2026-12-20-image-return.json").read_text(encoding="utf-8"))["rows"]
    rows = []
    counts = {"single": Counter(), "chain": Counter()}
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for p in range(3):
            await prepare(root / f"{p}.db", target=p)
        for old in previous:
            start, block, chain = old["start"], old["block"], old["chain_enabled"]
            a, p, d = KEYS[start]
            def rating(step, image, b=block):
                return codes[b, index(image.key), 2]
            off, on = [await sample(root / f"{p}.db", SEEDS[3*a+d], rating, chain=chain, timed=active)
                       for active in (False, True)]
            if (off["status"] != "weak" or off["keys"] != on["keys"] or on["codes"] != off["codes"]
                    or [index(k) for k in on["keys"]] != old["path"] or on["codes"] != old["codes"]):
                raise AssertionError("unmatched trajectory")
            counts["chain" if chain else "single"][on["status"]] += 1
            rows.append([chain, start, block, old["path"], on["codes"], off["status"], on["choice"], on["minute"]])
        timing, swaps = await controls(root)
    return {"trials": len(rows)*2 + len(timing)*3 + len(swaps), "counts": counts, "controls": timing,
            "swaps": swaps, "columns": ["chain", "start", "block", "path", "codes", "legacy", "choice", "minute"],
            "rows": rows}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), separators=(",", ":")))
