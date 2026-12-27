"""Stage 15: branch from the same tie and compare priorities with and without value tracking."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_priority import history
from memory_values import SHARED, VERBS

COMMON = (*SHARED, (0.75, -0.3296))
BRANCHES = {"evening": (0.96, -0.72), "morning": (-0.72, 0.96), "open": (0.5037, 0.5)}


async def replay(folder):
    results = {}
    for name, ratings in BRANCHES.items():
        for enabled in (True, False):
            key = name if enabled else name + "_off"
            rows = await history(folder / (key + ".db"), 0.99, 0.69, criteria=True, pause=True,
                                 timing=True, habit=True, preference=True, values=enabled,
                                 outcomes=list(zip(VERBS, (*COMMON, ratings), strict=True)))
            results[key] = rows
            fork, result = rows[-3]["priority"], rows[-2]["priority"]
            assert fork["lead"] == 0 and fork["selected"] is None
            assert result["selected"] == (None if name == "open" else name)
            if name == "open":
                assert result["lead"] == 0
            assert result == rows[-1]["priority"]
            assert all(row["contact"]["action"] == "none" for row in rows)
            if enabled:
                assert rows[:-2] == results["evening"][:-2]
                assert result["values"] == fork["values"]
                assert set(result["values"]["topics"]) == {"morning", "evening"}
                assert all(t["status"] == "recurring" and t["available"] for t in result["values"]["topics"].values())
            else:
                for live, control in zip(results[name], rows, strict=True):
                    priority = {k: v for k, v in live["priority"].items() if k != "values"}
                    assert {**live, "priority": priority} == control
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2, ensure_ascii=False))
