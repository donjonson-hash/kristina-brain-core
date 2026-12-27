"""Compare two directions of habit revision against the whole-history timing rule."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_priority import history

# A scripted bilingual fixture with fixed programme names and explicit appraisals.
NAMES = {"evening": "Evening Reading", "morning": "Morning Reading"}
VERBS = ("перенесли", "закрыли", "вернули", "получили", "потеряли", "нашли", "not moved", "not closed")
EARLIER = ((0.7, 0.25), (-0.65, -0.2), (0.2, -0.65), (-0.1, 0.9),
           (0.5, -1), (-0.35, 1), (0.4, -0.88), (-0.15, 1))
LATER = ((0.6, -1), (-0.8, 1), (0.3, -0.75), (-0.25, 1),
         (0.95, -0.2), (-0.3, 0.4), (0.95, -0.47), (0.3, 0.3))


async def replay(folder):
    results = {}

    async def run(name, ratings, enabled=True, reverse=False):
        rows = await history(folder / (name + ".db"), 0.8, 0.8, criteria=True, pause=True, timing=True,
                             habit=enabled, reverse=reverse, topic_names=NAMES,
                             outcomes=list(zip(VERBS[:len(ratings)], ratings, strict=True)))
        assert rows[-1]["priority"] == rows[-2]["priority"]
        assert all(r["contact"]["action"] == "none" for r in rows)
        results[name] = rows
        return rows

    for name, ratings, old, new in (("earlier", EARLIER, "clarified", "narrowed"),
                                    ("later", LATER, "narrowed", "clarified")):
        revised = await run(name, ratings)
        baseline = await run(name + "_off", ratings, enabled=False)
        for i, (left, right) in enumerate(zip(revised, baseline, strict=True)):
            assert left["wishes"] == right["wishes"] and left["contact"] == right["contact"]
            if i < 11:
                assert left["priority"].get("selected") == right["priority"].get("selected")
        first = revised[9]["priority"]["timing"]["habit"]
        assert first["established"] == old and first["pending"] == new and not first["changes"]
        p, q = revised[11]["priority"], baseline[11]["priority"]
        assert p["scores"] == q["scores"] and p["timing"]["samples"] == q["timing"]["samples"]
        review = p["timing"]["habit"]
        assert review["changes"] == 1 and review["established"] == new and review["excluded"] == 2
        assert review["without_habit"]["required_lead"] == q["criteria"]["required_lead"]
        assert review["without_habit"]["selected"] == q["selected"] != p["selected"]
        assert p["selected"] == ("evening" if name == "earlier" else None)

        mirrored = await run(name + "_mirror", ratings, reverse=True)
        assert mirrored[11]["priority"]["selected"] == ("morning" if name == "earlier" else None)
        single = await run(name + "_single", ratings[:6])
        assert single[-1]["priority"] == revised[9]["priority"]

    for name, ratings in (("weak", (*LATER[:-2], (0.95, -0.21), LATER[-1])),
                          ("strong", (*EARLIER[:-1], (0.2, 1)))):
        rows = await run(name, ratings)
        p = rows[-1]["priority"]
        review = p["timing"]["habit"]
        assert review["changes"] == 1 and review["without_habit"]["selected"] == p["selected"]
        assert p["selected"] == ("evening" if name == "strong" else None)
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2, ensure_ascii=False))
