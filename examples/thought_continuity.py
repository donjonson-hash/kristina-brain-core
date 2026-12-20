"""A previous selection, a fresh read and a broken link on matching SQLite copies."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from sandbox_probe import (
    AT,
    AUTHOR,
    CONTEXT,
    FUTURES,
    SCOPE,
    SEEDS,
    STORY,
    WISH,
    passive,
    paths,
    put,
    scripted,
    world,
)

from kristina_brain.imagination import Budget
from kristina_brain.interaction import Settings

DETAILS = {
    "harbor": ("tide", "Возможно, прилив заглушит конец рассказа."),
    "stage": ("curtain", "Возможно, занавес ещё будет закрыт."),
    "studio": ("voice", WISH),
}
TICKS = 8
BUDGET = Budget(branches=1, depth=2)


async def journal(path, *, cut):
    async with world(path, AT - timedelta(minutes=7)) as brain:
        await put(brain, "story", STORY, "fiction", ["theme." + k for k in FUTURES], proactive=True)
        for name, line in FUTURES.items():
            detail, words = DETAILS[name]
            link = "theme." + detail
            cues = ["theme." + name]
            if not cut:
                cues.append(link)
            await put(brain, name, line, "hypothesis", cues)
            await put(brain, detail, words, "statement" if detail == "voice" else "hypothesis", [link])
        if brain.clock.now_utc() != AT:
            raise AssertionError("unequal starting time")


async def observe(path, number, continuous):
    config = Settings(seed=number, aspiration=CONTEXT, imagination_budget=BUDGET,
                      continuous_imagination=continuous)
    async with world(path, AT) as brain:
        cycle = await brain.interaction(SCOPE, observer_id=AUTHOR, settings=config)
        rest = await cycle.recover(scripted(action="pause", minutes=30))
        if rest.imagination is not None:
            raise AssertionError("read during a break")
        rows, checks = [], []
        with passive(path):
            for minute in range(TICKS):
                brain.clock.set_utc(AT + timedelta(minutes=30 + minute))
                frame = await cycle.observe()
                view = frame.imagination
                if (not view or view.status not in ("imagined", "quiet") or not frame.reading
                        or frame.reading.intention or frame.outreach == "message" or view.steps > BUDGET.steps):
                    raise AssertionError((number, minute, frame))
                if view.branches and not await view.is_current(brain, SCOPE, observer_id=AUTHOR):
                    raise AssertionError("stale private view")
                current = paths(view)
                pair = current[0] if current else ()
                if len(current) > 1 or len(pair) > 2 or bool(view.wish) != ("voice" in pair):
                    raise AssertionError("budget or attribution failed")
                rows.append((frame.thought_step or "independent", pair, bool(view.wish)))
                checks.append((frame.reading, frame.assessment, frame.outreach, frame.return_status))
            if await brain.store.list_intentions(SCOPE):
                raise AssertionError("thought became work")
        return rows, checks


def follows(first, second):
    return len(first) == 2 and second == (first[1], DETAILS[first[1]][0])


async def experiment(root):
    intact, cut = root / "intact.db", root / "cut.db"
    await journal(intact, cut=False)
    await journal(cut, cut=True)
    records, counts = [], Counter()
    for number in SEEDS:
        trials = {}
        for arm, base in (("fresh", intact), ("thread", intact), ("cut", cut)):
            copy = root / f"{number}-{arm}.db"
            copyfile(base, copy)  # The journal's writer closed before forking.
            trials[arm] = await observe(copy, number, arm != "fresh")
        fresh, thread, broken = (trials[k][0] for k in ("fresh", "thread", "cut"))
        start = thread[0][1]
        if not start or start[0] != "story" or start != fresh[0][1] or start != broken[0][1]:
            raise AssertionError("unmatched first selection")
        if trials["fresh"][1] != trials["thread"][1]:
            raise AssertionError("private traversal changed the public decision or cost")
        for arm, (rows, _) in trials.items():
            counts[arm] += int(follows(start, rows[1][1]))
        if any(row != fresh[0] for row in fresh):
            raise AssertionError("fresh baseline drifted")
        if [r[0] for r in thread] != ["start", "extend", "alternative", "extend", "alternative", "extend", "ended", "quiet"]:
            raise AssertionError(thread)
        if [r[0] for r in broken] != ["start", "alternative", "alternative", "ended"] + ["quiet"] * 4:
            raise AssertionError(broken)
        for i in (0, 2, 4):
            if not follows(thread[i][1], thread[i + 1][1]):
                raise AssertionError("detail did not come from this parent")
        if (set(pair[-1] for _, pair, _ in thread[:6]) != set(FUTURES) | {k for k, _ in DETAILS.values()}
                or any(wish for _, _, wish in broken) or sum(wish for _, _, wish in thread) != 1):
            raise AssertionError("repetition, missing source or misplaced wish")
        records.append({"seed": number, "fresh": fresh[0], "thread": thread, "cut": broken})
    # All ordered mismatches preserve both marginals, excluding each trial's own child.
    swapped = [follows(first["thread"][0][1], other["thread"][1][1])
               for first in records for other in records if other is not first]
    return {
        "mode": "scripted_after_rest", "minutes": list(range(TICKS)), "pause_minutes": 30,
        "triples": len(records), "frames": 3 * len(records) * TICKS, "matching_second_steps": dict(counts),
        "all_other_seed_pairings": {"matched": sum(swapped), "total": len(swapped)},
        "first_selections": dict(Counter(row["thread"][0][1][1] for row in records)),
        "row_fields": ["step", "source_ids", "verified_previous_wish"],
        "fresh_row_repeated_every_minute": True, "passive_commits": 0, "records": records,
    }


async def replay():
    with TemporaryDirectory() as directory:
        return await experiment(Path(directory))


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), ensure_ascii=False, indent=2))
