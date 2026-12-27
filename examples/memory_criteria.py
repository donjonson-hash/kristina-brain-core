"""Same scores, different margins. Fresh SQLite per synthetic life history."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_priority import history

A = (0.87, 0.63, (0.58, 0.52))
B = (0.93, 0.57, (0.5203, 0.5803))


async def replay(folder):
    cases = {
        "matched_a": A, "matched_b": B,
        "fixed_a": A, "fixed_b": B,
        "caution": (0.90, 0.60, (0.15, 0.80)),
        "fixed_caution": (0.90, 0.60, (0.15, 0.80)),
        "same_events_a": (0.90, 0.60, (0.58, 0.52)),
        "same_events_b": (0.60, 0.90, (0.58, 0.52)),
        "no_choice": (0.80, 0.80, (0.90, 0.10)),
        "one_sided": (0.90, 0.60, (0.90, None)),
        "equal_feedback": (0.90, 0.60, (0.50, 0.50)),
        "weak_feedback": (0.90, 0.60, (0.51, 0.50)),
        "balance": A,
    }
    results = {}
    for name, (first, second, reactions) in cases.items():
        pairs = [("перенесли", reactions)]
        if name == "balance":
            pairs.append(("закрыли", (0.2, 0.8)))
        rows = await history(folder / (name + ".db"), first, second,
                             criteria=not name.startswith("fixed_"), outcomes=pairs)
        assert rows[2]["priority"] == rows[3]["priority"]
        assert rows[-2]["priority"] == rows[-1]["priority"]
        assert all(t["contact"]["action"] == "none" for t in rows)
        results[name] = rows

    def last(key):
        return results[key][-1]["priority"]

    a, b = last("matched_a"), last("matched_b")
    assert a["scores"] == b["scores"] and a["lead"] == b["lead"]
    assert a["selected"] == "evening" and b["status"] == "unresolved"
    for tag in ("a", "b"):
        assert last("same_events_" + tag)["criteria"]["required_lead"] == (0.035 if tag == "a" else 0.065)
    for key in ("matched_a", "matched_b", "caution"):
        fixed = key.replace("matched_", "fixed_") if key != "caution" else "fixed_caution"
        for live, control in zip(results[key], results[fixed], strict=True):
            assert live["contact"] == control["contact"]
            assert live["wishes"] == control["wishes"]
            assert "criteria" not in control["priority"]
            if "criteria" in live["priority"]:
                baseline = live["priority"]["criteria"]["fixed_rule"]
                assert all(control["priority"][k] == v for k, v in baseline.items())
    assert last("fixed_caution")["selected"] == "morning" and last("caution")["selected"] is None
    for key in ("no_choice", "one_sided", "equal_feedback", "weak_feedback"):
        assert last(key)["criteria"]["last_outcome"] is None
    report = last("balance")["criteria"]
    assert (report["favorable"], report["unfavorable"], report["required_lead"]) == (1, 1, 0.05)
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2, ensure_ascii=False))
