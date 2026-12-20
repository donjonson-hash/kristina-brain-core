"""Replay the frozen transfer set separately, including the recorded misses."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from choice import EVENTS, PANEL, deliver, engine

from kristina_brain.deliberation import preview_choice


async def evaluate(path: Path) -> None:
    data = json.loads(PANEL.with_name("2026-12-19-choice-transfer.json").read_text(encoding="utf-8"))
    groups: dict[str, Counter[str]] = {"T": Counter(), "F": Counter()}
    brain = engine(path)
    await brain.start()
    try:
        for n, line in enumerate(EVENTS[:2], 1):
            await deliver(brain, n, line)
        for case in data:
            counts = groups[case["id"][0]]
            view = await preview_choice(brain, "demo", observer_id="writer", scene_id=case["id"],
                                        actions=tuple(case["actions"]))
            expected = case["expected"]
            observed = list(view.effects)
            if observed != case["actual"] or view.recommended != case["recommended"] or view.outcome != case["outcome"]:
                raise AssertionError(case["id"])
            counts["exact_scenes"] += int(observed == expected)
            counts["scenes"] += 1
            for seen, gold in zip(observed, expected, strict=True):
                counts["actions"] += 1
                counts["correct"] += int(seen == gold)
                counts["wrong_non_abstentions"] += int(seen != "unknown" and seen != gold)
            if expected[0] == "conflict" and "aligned" in expected:
                counts["opportunities"] += 1
                counts["correct_switches"] += int(view.recommended == expected.index("aligned"))
            elif view.outcome == "switch":
                counts["wrong_switches_on_controls"] += 1
    finally:
        await brain.shutdown()
    for group, counts in groups.items():
        print(group, dict(counts))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(evaluate(Path(tmp) / "transfer.db"))
