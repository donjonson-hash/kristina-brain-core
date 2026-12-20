"""Replay six separately rated decks in isolated copies. No actor or live dialogue."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from affect_cards import CONDITIONS, KEYS, SEEDS, deck
from novel_imagery import AT, AUTHOR, SCOPE, passive, prepare, render, scripted, world

from kristina_brain.emotions import FAST_STATE_KEYS
from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings

DATA = Path(__file__).resolve().parents[1] / "docs" / "experiments"


def ratings():
    answers = json.loads((DATA / "2026-12-20-affect-ratings.json").read_text(encoding="utf-8"))
    records = {}
    duplicates = []
    for s, codes in enumerate(answers):
        for (key, label), code in zip(deck(s), codes.split(), strict=True):
            Feeling.parse(code)
            ident = (s // 3, key, label)
            if ident in records:
                duplicates.append([s, key, label, records[ident], code])
            else:
                records[ident] = code
    if len(duplicates) != 18 or set(records) != set(product(range(2), range(27), range(3))):
        raise ValueError("incomplete or mismatched decks")
    return records, duplicates


def compare(ratings):
    by_label = {}
    for c, label in enumerate(CONDITIONS):
        pairs = [(ratings[0, i, c], ratings[1, i, c]) for i in range(27)]
        by_label[label] = {
            "counts": Counter(x[0] for pair in pairs for x in pair),
            "joy_by_block": [sum(pair[b][0] == "j" for pair in pairs) for b in range(2)],
            "agreement": sum(a[0] == b[0] for a, b in pairs),
        }
    paired = {}
    for c in (1, 2):
        transitions = Counter()
        for b, i in product(range(2), range(27)):
            own, other = ratings[b, i, 0][0] == "j", ratings[b, i, c][0] == "j"
            transitions["both" if own and other else "own" if own else "control" if other else "neither"] += 1
        paired[CONDITIONS[c]] = transitions
    changes = {}
    for axis, name in enumerate(("activity", "place", "detail")):
        indices = [(i, j) for i, j in combinations(range(27), 2)
                   if [n for n in range(3) if KEYS[i][n] != KEYS[j][n]] == [axis]]
        switches = []
        for i, j in indices:
            for c in range(3):
                a, b = [(ratings[r, i, c][0], ratings[r, j, c][0]) for r in range(2)]
                if a == b and a[0] != a[1]:
                    switches.append([i, j, c, *a])
        changes[name] = {"repeated_switches": len(switches), "pairs": len(indices) * 3, "examples": switches}
    return {"attribution": by_label, "paired_joy": paired, "one_changed_component": changes}


async def sample(path, index, code):
    a, p, d = KEYS[index]
    calls = 0

    async def replay(image):
        nonlocal calls
        calls += 1
        if image.key != (f"a{a}", f"p{p}", f"d{d}") or image.origin != "imagination":
            raise AssertionError("wrong scene")
        return Feeling.parse(code)

    async with world(path, AT) as brain:
        settings = Settings(seed=SEEDS[3*a + d], value_imagery=True)
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=settings)
        await cycle.recover(scripted(action="pause", minutes=30))
        with passive(path):
            brain.clock.advance(minutes=30)
            frame = await cycle.observe()
            if frame.reading.intention or frame.imagination.wish or frame.outreach == "message":
                raise AssertionError("unintended action")
            control = await cycle.image_state(frame)
            state = await cycle.appraise_image(frame, replay)
            if state.baseline != control.state or control.feeling or state.delta["loneliness"]:
                raise AssertionError("changed baseline or phantom contact")
            if await cycle.appraise_image(await cycle.observe(), replay) != state or calls != 1:
                raise AssertionError("same event counted twice")
            samples = []
            for minute in (60, 180):
                brain.clock.set_utc(AT.replace(minute=30, hour=AT.hour + minute // 60))
                later = await cycle.observe()
                observed = await cycle.image_state(later)
                if later.revisit.image or observed.feeling or await brain.store.list_intentions(SCOPE):
                    raise AssertionError("unexpected reactivation")
                if any(abs(observed.delta[k] - state.delta[k] * 2 ** (-minute/60)) > 0.0002 for k in FAST_STATE_KEYS):
                    raise AssertionError("unexpected attenuation")
                samples.append(list(observed.delta.values()))
            return dict(control.state), list(state.delta.values()), samples


async def run():
    records, repeats = ratings()
    stats = compare(records)
    stats["repeats"] = {"same_category": sum(a[0] == b[0] for *_, a, b in repeats),
                        "same_code": sum(a == b for *_, a, b in repeats), "total": len(repeats), "records": repeats}
    rows = []
    baselines = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for place in range(3):
            await prepare(root / f"{place}.db", target=place)
        for i, key in enumerate(KEYS):
            for block, c in product(range(2), range(3)):
                code = records[block, i, c]
                path = root / "trial.db"
                copyfile(root / f"{key[1]}.db", path)
                baseline, delta, samples = await sample(path, i, code)
                if baselines.setdefault(key[1], baseline) != baseline:
                    raise AssertionError("unmatched baselines")
                rows.append([i, block, c, code, delta, *samples])
    return {"summary": stats, "conditions": CONDITIONS, "axes": FAST_STATE_KEYS, "baseline_by_place": baselines,
            "scenes": [[key, render(key)] for key in KEYS],
            "columns": ["scene", "block", "condition", "code", "delta_0", "delta_60", "delta_180"],
            "rows": rows, "passive_commits": 0}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), ensure_ascii=False, separators=(",", ":")))
