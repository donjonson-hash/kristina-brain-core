"""Matched histories that differ in the availability of evidence about a prior wait."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_priority import history

# First observe an open choice, then compare complete feedback, a new close call and a decisive update.
CLARITY = [(0.7, 0.25), (0.5, 0.5), (0.95, 0.1)]
NARROWING = [(0.6, -1.0), (-0.71, 1.0), (0.95, 0.1)]
VERBS = ("перенесли", "закрыли", "вернули", "получили")


async def replay(folder):
    results = {}

    async def case(name, ratings, *, enabled=True, **delays):
        rows = await history(folder / (name + ".db"), 0.8, 0.8, criteria=True, pause=True, timing=enabled,
                             outcomes=list(zip(VERBS[:len(ratings)], ratings, strict=True)), **delays)
        assert rows[2]["priority"] == rows[3]["priority"]
        assert rows[-2]["priority"] == rows[-1]["priority"]
        assert all(r["contact"]["action"] == "none" for r in rows)
        if enabled:
            assert not rows[4]["priority"]["timing"]["samples"]
        results[name] = rows
        return rows

    for name, pairs, earlier in (("clarified", CLARITY, False), ("narrowed", NARROWING, True)):
        normal = await case(name, pairs)
        disabled = await case(name + "_off", pairs, enabled=False)
        late_check = await case(name + "_review", pairs, review_hours=24)
        late_registration = await case(name + "_registration", pairs, registration_hours=24)
        late_event = await case(name + "_arrival", pairs, arrival_hours=24)
        # This is the first new comparison after the wait was evaluated.
        result = normal[5]["priority"]
        assert result["pause"]["attention"]["last"]["status"] == name
        assert (result["selected"] is not None) == earlier
        assert normal[5]["wishes"] == disabled[5]["wishes"]
        assert normal[5]["contact"] == disabled[5]["contact"]
        assert "timing" not in disabled[5]["priority"]
        assert all(disabled[5]["priority"][k] == v for k, v in result["timing"]["without_timing"].items())
        assert result["selected"] != disabled[5]["priority"]["selected"]
        assert late_check[5]["at"] == late_registration[5]["at"]
        assert late_check[5]["wishes"] == late_registration[5]["wishes"]
        assert late_check[5]["priority"]["timing"] == result["timing"]
        for late in (late_registration, late_event):
            assert late[5]["priority"]["selected"] != result["selected"]
            assert late[5]["priority"]["timing"]["samples"][0]["seconds"] == 90360
        assert result["timing"]["samples"][0]["seconds"] == 3960
        assert all(r[6]["priority"]["selected"] == "evening" for r in (normal, disabled, late_registration))

    repeated = await case("repeated", [*CLARITY, (0.5, 0.5)])
    before, after = (repeated[i]["priority"]["timing"] for i in (5, 7))
    assert len(after["samples"]) == 2 and 0 < before["adjustment"] < after["adjustment"] < 0.024
    for key, pair in (("one_sided", (0.9, None)), ("still_open", (0.5, 0.5))):
        neutral = await case(key, [pair, (0.5, 0.5)])
        assert not neutral[-1]["priority"]["timing"]["samples"]
    close = await case("insufficient", [NARROWING[0], (-0.87, 1.0)])
    assert close[-1]["priority"]["status"] == "unresolved"
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2, ensure_ascii=False))
