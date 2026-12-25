"""Matched histories for a retained priority in the face of contrary feedback."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_priority import history

MOVE = ("перенесли", (-0.25, 1))
CLOSE = ("закрыли", (1, -0.30))
GET = ("получили", (0.374, 0.174))
RETURN = ("вернули", (0.45, 0.53))
REPEATED = (MOVE, CLOSE, GET, RETURN)
INTERRUPTED = (GET, MOVE, CLOSE, RETURN)
COSTS = (("перенесли", (-0.12, -0.02)), ("закрыли", (-0.11, -0.02)))


async def replay(folder):
    results = {}

    async def run(name, outcomes, *, initial=(0.9, 0.35), enabled=True, reverse=False):
        rows = await history(folder / (name + ".db"), *initial, criteria=True, pause=True,
                             timing=True, habit=True, preference=enabled, reverse=reverse, outcomes=outcomes)
        assert rows[2]["priority"] == rows[3]["priority"]
        assert rows[-1]["priority"] == rows[-2]["priority"]
        assert all(row["contact"]["action"] == "none" for row in rows)
        results[name] = rows
        return rows[-1]["priority"]

    for name, events, initial in (("repeated", REPEATED, (0.9, 0.35)),
                                  ("interrupted", INTERRUPTED, (0.9, 0.35)),
                                  ("costs", COSTS, (0.96, 0.24))):
        live = await run(name, events, initial=initial)
        control = await run(name + "_off", events, initial=initial, enabled=False)
        for a, b in zip(results[name], results[name + "_off"], strict=True):
            assert a["wishes"] == b["wishes"] and a["contact"] == b["contact"]
            assert "preference" not in b["priority"]
            if "preference" in a["priority"]:
                baseline = a["priority"]["preference"]["without_preference"]
                assert baseline["required_lead"] == b["priority"]["criteria"]["required_lead"]
                assert baseline["selected"] == b["priority"]["selected"]
        assert control["selected"] is None
        assert live["selected"] == (None if name == "interrupted" else "evening")
        mirror = await run(name + "_mirror", events, initial=initial, reverse=True)
        assert mirror["selected"] == (None if name == "interrupted" else "morning")

    left, right = (results[k][-1]["priority"] for k in ("repeated", "interrupted"))
    assert left["scores"] == right["scores"] and left["lead"] == right["lead"]
    assert left["preference"]["without_preference"] == right["preference"]["without_preference"]
    assert left["preference"]["unassisted"] == 2 and right["preference"]["unassisted"] == 1
    for p in (left, right):
        assert p["criteria"]["last_outcome"]["difference"] == -0.08
        assert (p["criteria"]["favorable"], p["criteria"]["unfavorable"]) == (1, 3)
    costs = results["costs"][-1]["priority"]["preference"]
    assert costs["adverse"] == 2
    stronger = await run("stronger", (COSTS[0], ("закрыли", (-0.14, -0.02))), initial=(0.96, 0.24))
    assert stronger["selected"] is None and stronger["preference"]["relief"] < costs["relief"]
    for name, ratings, winner in (("open", (0.2, 0.5), None), ("switch", (-0.8, 0.9), "morning")):
        p = await run(name, (*REPEATED, ("нашли", ratings)))
        assert p["preference"]["unassisted"] == 2 and p["selected"] == winner
    neutral = await run("neutral", (("перенесли", (0.4, 0.4)), ("закрыли", (0.3, 0.52))),
                        initial=(0.96, 0.24))
    assert neutral["preference"]["unassisted"] == 2 and neutral["preference"]["adverse"] == 1
    partial = await run("one_sided", (*REPEATED, ("нашли", (0.4, None))))
    assert partial["preference"]["relief"] == 0
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2, ensure_ascii=False))
