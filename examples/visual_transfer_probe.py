"""Run the frozen validation and, separately, an experimental composition control."""
from __future__ import annotations

import asyncio
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import timedelta
from itertools import product
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from novel_imagery import ACTIVITIES, AT, AUTHOR, SCOPE, image_cues, passive, record, scripted, world
from taste_cards import SUBJECTS, TEST, TRAIN, render
from taste_probe import DATA, decision, read

from kristina_brain.aesthetics import infer, validate
from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings
from kristina_brain.private_loop import start
from kristina_brain.scene_preferences import VisualTransfer, open_study

ARMS = ("off", "learned", "inverse")


def validation():
    locked = json.loads((DATA / "2026-12-20-taste-decision.json").read_text(encoding="utf-8"))
    if json.loads(json.dumps(decision())) != locked:
        raise AssertionError("training result changed")
    result = validate(infer(read(TRAIN)), read(TEST))
    if result is None:
        return {"result": "undecided"}
    return {"subjects": TEST, "direction": [result.axis, result.value],
            "pairs": result.pairs, "support": result.support,
            "result": "supported" if min(result.support) >= 3 else "not_confirmed"}


def triad(polarity, rotation):
    # One minority value per column. Include complementary sets, with rotated IDs.
    return {f"sense.{i}": tuple(polarity if axis == (i+rotation) % 3 else 1-polarity
                                for axis in range(3)) for i in range(3)}


async def prepare(path, subject, cues):
    sites = (subject, *[s for s in TEST if s != subject][:2])
    details = {source: render(subject, bits, 0).removeprefix(SUBJECTS[subject][0]).strip()
               for source, bits in cues.items()}
    await prepare_sites(path, [SUBJECTS[s][0] for s in sites], details)


async def prepare_sites(path, sites, details):
    async with world(path, AT - timedelta(days=3)) as brain:
        for day in range(3):
            brain.clock.set_utc(AT - timedelta(days=3-day))
            for i, site in enumerate(sites):
                await record(brain, f"visit.{day}.{i}", site, "observed",
                             [f"topic.p{i}"], curious=i == 0)
        brain.clock.set_utc(AT - timedelta(minutes=35))
        for i, (source, detail) in enumerate(details.items()):
            await record(brain, f"act.{i}", ACTIVITIES[i][0], "statement", image_cues(activity=f"a{i}"))
            await record(brain, source, detail, "observed", image_cues(detail=f"d{i}"))
        for i, site in enumerate(sites):
            await record(brain, f"story.{i}", "В рассказе наступило утро.", "fiction", [f"theme.city{i}"])
            await record(brain, f"site.{i}", site, "hypothesis",
                         [f"theme.city{i}", f"topic.p{i}", *image_cues(place=f"p{i}")])
        brain.clock.set_utc(AT)
        fast = await brain.store.load_fast_state(SCOPE)
        fast["state"]["curiosity"], fast["updated_at"] = 0.85, AT.isoformat()
        await brain.store.save_fast_state_atomic(SCOPE, fast)
        state = await brain.homeostasis.load_state(SCOPE)
        state.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(SCOPE, state)


async def sample(base, subject, cues, seed, training):
    def bind(study):
        return None if training is None else VisualTransfer(study, training, subject=str(subject), features=cues)

    return await sample_site(base, cues, seed, bind)


async def sample_site(base, cues, seed, bind, *, energy=None):
    copy = base.with_name("trial.db")
    copyfile(base, copy)
    seen = []

    async def observe(image):
        if image.place.source_id != "site.0" or image.origin != "imagination":
            raise AssertionError("place or origin changed")
        seen.append((image.activity.value, cues[image.detail.source_id]))
        return Feeling.parse("n0")

    async with world(copy, AT) as brain:
        if energy is not None:
            fast = await brain.store.load_fast_state(SCOPE)
            fast["state"]["energy"] = energy
            await brain.store.save_fast_state_atomic(SCOPE, fast)
        study = await open_study(brain, SCOPE, observer_id=AUTHOR)
        transfer = bind(study)
        settings = Settings(seed=seed, timed_revisit=True, detail_study=transfer)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(copy):
            run = start(cycle, minutes=31, judge=observe)
            if (await run.task != "elapsed" or len(seen) != 1 or run.events[29].kind != "formed"
                    or await brain.store.list_intentions(SCOPE)):
                raise AssertionError("expected one private image without an intention")
    return seen[0]


async def compare(root, subject, polarity, rotation):
    base = root / "city.db"
    cues = triad(polarity, rotation)
    await prepare(base, subject, cues)
    training = read(TRAIN)
    panels = (None, training, tuple(replace(row, score=4-row.score) for row in training))
    choices = [infer(p).selected if p else None for p in panels]
    rows = []
    for i in range(12):
        seed = 10601 + 12*(subject-6) + i
        results = [await sample(base, subject, cues, seed, p) for p in panels]
        if len({activity for activity, _ in results}) != 1:
            raise AssertionError("activity changed")
        for (_, bits), direction in zip(results, choices, strict=True):
            if bits != results[0][1]:
                if direction is None or [b for b in cues.values() if b[direction.axis] == direction.value] != [bits]:
                    raise AssertionError("change without a unique match")
        rows.append([subject, polarity, rotation, seed, results[0][0],
                     *["".join(map(str, bits)) for _, bits in results]])
    return rows


def execute(args):
    with TemporaryDirectory() as folder:
        return asyncio.run(compare(Path(folder), *args))


def replay():
    check = validation()
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = [row for batch in pool.map(execute, product(TEST, range(2), range(3))) for row in batch]
    summary = {}
    for arm, index in zip(ARMS, (5, 6, 7), strict=True):
        summary[arm] = {
            "changed": sum(r[index] != r[5] for r in runs),
            "ones_by_axis": [sum(row[index][axis] == "1" for row in runs) for axis in range(3)],
        }
    return {"validation": check, "composition": summary,
            "columns": ["subject", "minority", "rotation", "seed", "activity", *ARMS], "runs": runs}


if __name__ == "__main__":
    print(json.dumps(replay(), separators=(",", ":")))
