"""Controlled histories of returning to a topic and retaining more than one interest."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_priority import history

VERBS = ("перенесли", "закрыли", "получили", "вернули", "нашли", "потеряли", "moved")
SHARED = ((0.29, 1), (1, 0.01), (-0.31, 1), (1, -0.65), (-0.97, 1))
LIMITED = ((0.07, 0.78), (0.78, -0.21), *SHARED[2:], (-1, -1), (0.95, 0.95))
MOOD = ((-0.55, 0.09), (1, 0.03), (-0.95, 0.35), (1, -0.65), (0.4, 0.4))


async def replay(folder):
    results = {}

    async def run(name, pairs, initial=(0.99, 0.69), *, enabled=True, **kwargs):
        rows = await history(folder / (name + ".db"), *initial, criteria=True, pause=True, timing=True,
                             habit=True, preference=True, values=enabled,
                             outcomes=list(zip(VERBS[:len(pairs)], pairs, strict=True)), **kwargs)
        assert rows[-1]["priority"] == rows[-2]["priority"]
        assert all(r["contact"]["action"] == "none" for r in rows)
        results[name] = rows
        return rows[-1]["priority"]

    # Three different explanations of an apparent return.
    rival = await run("rival", ((0.15, 0.8), (0.35, -1), (0.5, 0.5)), (0.9, 0.65))
    own = await run("own", ((-0.91, -0.27), (1, 0.005), (0.5, 0.5)), (0.6, 0.35),
                    background=8, background_at=0)
    assert rival["values"]["topics"]["evening"]["status"] == "inconclusive"
    own_topic = own["values"]["topics"]["evening"]
    assert own_topic["status"] == "provisional" and own_topic["sufficient"] == 1
    assert not results["own"][5]["priority"]["values"]["topics"]

    plain = await run("plain", MOOD, (0.6, 0.35))
    warmer = await run("background", MOOD, (0.6, 0.35), background=8)
    for k in ("morning", "evening"):
        for a, b in zip(plain["values"]["topics"][k]["returns"], warmer["values"]["topics"][k]["returns"], strict=True):
            assert all(a[field] == b[field] for field in a if field not in ("at", "confirmed_at"))
    assert results["plain"][7]["priority"]["scores"] != results["background"][7]["priority"]["scores"]
    assert plain["values"]["topics"]["morning"]["status"] == "provisional"
    assert plain["values"]["topics"]["evening"]["status"] == "recurring"
    repeated = await run("repeat", ((0.6, 0.4), (0.8, 0.3), (0.9, 0.2)))
    assert repeated["values"]["status"] == "undetermined"
    partial = await run("partial", (*SHARED[:2], (0.4, None)))
    assert not partial["values"]["topics"]

    # The same six choices can coexist with an open priority or a selected one.
    for name, final, selected in (("both", (1, 1), None), ("tie", (0.75, -0.3296), None),
                                  ("morning", (0.25, 1), "morning")):
        p = await run(name, (*SHARED, final))
        assert p["selected"] == selected
        if name == "tie":
            assert p["lead"] == 0
        assert p["values"]["topics"] == results["both"][-1]["priority"]["values"]["topics"]
        assert all(t["needed"] == 2 and t["sufficient"] == 0 for t in p["values"]["topics"].values())
        assert set(p["values"]["topics"]) == {"morning", "evening"}
    mirror = await run("mirror", (*SHARED, (0.25, 1)), reverse=True)
    assert mirror["selected"] == "evening"
    restored = await run("restored", LIMITED, (0.77, 0.47))
    before = results["restored"][-3]["priority"]
    assert not before["values"]["topics"]["evening"]["available"]
    assert restored["values"]["topics"]["evening"]["available"]
    assert before["selected"] == restored["selected"] == "morning"
    assert before["values"]["topics"]["evening"]["returns"] == restored["values"]["topics"]["evening"]["returns"]

    for name, pairs, initial in (("both", (*SHARED, (1, 1)), (0.99, 0.69)),
                                 ("restored", LIMITED, (0.77, 0.47)), ("plain", MOOD, (0.6, 0.35))):
        await run(name + "_off", pairs, initial, enabled=False)
        for a, b in zip(results[name], results[name + "_off"], strict=True):
            assert "values" not in b["priority"]
            priority = {k: v for k, v in a["priority"].items() if k != "values"}
            assert {**a, "priority": priority} == b
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2, ensure_ascii=False))
