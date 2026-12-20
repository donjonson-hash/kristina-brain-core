"""Three independent subjects, balanced exposure, mirrored histories and one quiet interval."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from itertools import groupby, permutations
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from affect_cards import KEYS, SEEDS
from image_affect_probe import ratings
from novel_imagery import ACTIVITIES, AT, AUTHOR, DETAILS, PLACES, SCOPE, image_cues, passive, record, scripted, world

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings
from kristina_brain.private_loop import start

# Per role A, B, C. Every subject occurs once on each of twelve days.
CASES = {
    "symmetric": ((12, 12, 12), ""),
    "pause": ((12, 9, 8), "A"),
    "stay": ((12, 8, 8), "AA"),
    "return": ((12, 10, 8), "ABA"),
    "explore": ((12, 11, 10), "ABC"),
}
SITES = (0, 1, 2)


async def prepare(path, counts, order, labels):
    async with world(path, AT - timedelta(days=12)) as brain:
        for day in range(12):
            brain.clock.set_utc(AT - timedelta(days=12-day))
            for i in order:
                await record(brain, f"visit.{day}.{i}", PLACES[i][1], "observed",
                             [f"topic.p{labels[i]}"], curious=day < counts[i])

        brain.clock.set_utc(AT - timedelta(minutes=35))
        for i in SITES:
            await record(brain, f"act.{i}", ACTIVITIES[i][0], "statement", image_cues(activity=f"a{i}"))
            await record(brain, f"sense.{i}", DETAILS[i][0], "observed", image_cues(detail=f"d{i}"))
        for i in order:
            # Disjoint roots prevent a different topic from becoming an immediate association.
            theme = f"theme.city{labels[i]}"
            await record(brain, f"story.{i}", "В рассказе наступило утро.", "fiction", [theme])
            await record(brain, f"site.{i}", PLACES[i][0], "hypothesis",
                         [theme, f"topic.p{labels[i]}", *image_cues(place=f"p{i}")])
        brain.clock.set_utc(AT)
        fast = await brain.store.load_fast_state(SCOPE)
        fast["state"]["curiosity"], fast["updated_at"] = 0.85, AT.isoformat()
        await brain.store.save_fast_state_atomic(SCOPE, fast)
        local = await brain.homeostasis.load_state(SCOPE)
        local.energy.v_cognitive = 0.965
        await brain.homeostasis.save_state(SCOPE, local)


async def sample(path, seed=1001, block=None):
    seen, codes = [], []
    panel, _ = ratings()

    async def judge(image):
        key = tuple(int(token[1:]) for token in image.key)
        if (image.origin != "imagination" or key in seen or image.place.source_id != f"site.{key[1]}"
                or image.activity.source_id != f"act.{key[0]}" or image.detail.source_id != f"sense.{key[2]}"):
            raise AssertionError("unknown source or repeated scene")
        seen.append(key)
        codes.append("j2" if block is None else panel[block, KEYS.index(key), 2])
        return Feeling.parse(codes[-1])

    async with world(path, AT) as brain:
        settings = Settings(seed=seed, timed_revisit=True)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            run = start(cycle, minutes=540, judge=judge, episode_limit=3)
            status = await run.task
            events = run.events
            if await brain.store.list_intentions(SCOPE):
                raise AssertionError("unexpected intention")
    spans = []
    for tick, group in groupby(events, key=lambda t: (t.kind, t.episode, t.image, t.basis, t.interest_reason)):
        segment = list(group)
        spans.append([segment[0].minute, segment[-1].minute, *tick])
    if ([e.minute for e in events] != list(range(1, len(events) + 1))
            or status not in ("quiet", "spent", "elapsed", "expired") or (status == "elapsed" and len(events) != 540)
            or [(e.episode, e.image) for e in events if e.kind == "formed"] != [(i+1, i) for i in range(len(seen))]
            or any(e.basis != "affect" or e.image != e.episode-1 for e in events if e.kind == "returned")):
        raise AssertionError((status, seen, spans))
    return status, seen, codes, spans


async def inspect_copy(path, counts, labels):
    # A separate copy checks the entire starting field without touching the measured worker.
    async with world(path, AT) as brain:
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=Settings(seed=1001, timed_revisit=True))
        await cycle.recover(scripted(action="pause", minutes=30))
        brain.clock.advance(minutes=30)
        interest = (await cycle.observe()).imagination.interest
        if {o.source_id: (o.topic, o.days, o.curious_days, o.visits) for o in interest.options} != {
            f"site.{i}": (f"topic.p{labels[i]}", 12, counts[i], 0) for i in SITES
        }:
            raise AssertionError("unequal access or changed history")
        return round(interest.capacity, 8)


async def trial(root, name, assignment, variant, block, seed):
    counts, expected = CASES[name]
    order = SITES[::-1] if variant == "reverse" else SITES
    labels = (2, 0, 1) if variant == "rename" else SITES
    physical = tuple(counts[role] for role in assignment)
    path = root / "study.db"
    await prepare(path, physical, order, labels)
    audit = root / "audit.db"
    copyfile(path, audit)
    capacity = await inspect_copy(audit, physical, labels)
    status, seen, codes, spans = await sample(path, seed, block)
    result = "".join("ABC"[assignment[place]] for _, place, _ in seen)
    if block is None:
        terminal = {0: "quiet", 1: "elapsed", 2: "elapsed", 3: "spent"}[len(expected)]
        if result != expected or status != terminal or (len(result) < 3 and spans[-1][-1] != "tie"):
            raise AssertionError((name, assignment, status, result, spans))
    elif not result or not expected.startswith(result) or (status == "expired" and len(result) != 1):
        raise AssertionError("a rating changed an earlier selection")
    return [name, assignment, variant, block, seed, capacity, result, seen, codes, status, spans]


def execute(spec):
    with TemporaryDirectory() as directory:
        return asyncio.run(trial(Path(directory), *spec))


def schedule():
    for name, (counts, _) in CASES.items():
        distinct = set()
        for assignment in permutations(SITES):
            physical = tuple(counts[i] for i in assignment)
            if physical in distinct:
                continue
            distinct.add(physical)
            for variant in ("base", "reverse", "rename", "seed"):
                yield name, assignment, variant, None, 1002 if variant == "seed" else 1001
            if name == "return":
                # Sweep every starting combination of activity and detail, with both anonymous panels.
                for seed in SEEDS:
                    for block in range(2):
                        yield name, assignment, "panel", block, seed


def replay():
    journals, runs, controls, panels = [], [], Counter(), Counter()
    references = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(execute, schedule()):
            name, assignment, variant, block, seed, capacity, result, seen, codes, status, spans = row
            if block is None:
                controls[name] += 1
                if variant == "base":
                    references[name, assignment] = capacity, seen, spans
                previous, scenes, timeline = references[name, assignment]
                if previous != capacity or timeline != spans or (variant != "seed" and scenes != seen):
                    raise AssertionError("changed capacity, order effect or label effect")
            else:
                panels[result] += 1
            if spans not in journals:
                journals.append(spans)
            runs.append([*row[:-1], journals.index(spans)])
    return {
        "curious_days": {key: counts for key, (counts, _) in CASES.items()},
        "controls": controls, "panel_sequences": panels,
        "columns": ["case", "roles_by_place", "variant", "block", "seed", "capacity", "sequence", "scenes",
                    "ratings", "status", "journal"],
        "span_columns": ["from", "through", "kind", "episode", "ordinal", "basis", "interest_reason"],
        "journals": journals, "runs": runs,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), separators=(",", ":")))
