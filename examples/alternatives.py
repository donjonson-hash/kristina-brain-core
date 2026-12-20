"""Replay one plan at a time. No second option or expected result enters the generator."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from choice import EVENTS, PANEL, deliver, engine

from kristina_brain.alternatives import preview_alternatives

PHONE_PLAN = "Я сама решу за него, кому позвонить."
CASES = PANEL.with_name("2026-12-19-alternatives.json")


async def replay(path: Path) -> dict[str, Any]:
    timeline = []
    panels: dict[str, Counter[str]] = {"P": Counter(), "U": Counter()}
    archive: Counter[str] = Counter()

    async def read(scene: str, action: str) -> dict[str, Any]:
        view = await preview_alternatives(brain, "demo", observer_id="writer", scene_id=scene, action=action)
        return dict(
            status=view.review.status, outcome=view.review.outcome, recommended=view.review.recommended,
            sources=[g.statement.source_id for g in view.review.grounds],
            plans=[asdict(p) for p in view.proposals],
        )

    brain = engine(path)
    await brain.start()
    try:
        timeline.append(await read("phone", PHONE_PLAN))
        for n, text in enumerate(EVENTS[:3], 1):
            await deliver(brain, n, text)
            timeline.append(await read("phone", PHONE_PLAN))
        for i in range(16):
            await brain.ingest_message(scope_id="demo", event_id=f"neutral{i}", user_input="Слушаю.")
            await deliver(brain, i + 4, "Хорошо.")
        await brain.run_sleep_consolidation("demo")
    finally:
        await brain.shutdown()
    brain = engine(path)
    await brain.start()
    try:
        before = await brain.store.get_expectation_state("demo")
        timeline.append(await read("phone", PHONE_PLAN))
        for case in json.loads(CASES.read_text(encoding="utf-8")):
            result = await read(case["id"], case["action"])
            plans = result["plans"]
            if (result["status"] != "ok" or plans != case["plans"]
                    or bool(plans) != (case["expected"] == "generate")
                    or any(p["recipient"] != case["recipient"] for p in plans)):
                raise AssertionError(case["id"])
            counts = panels[case["id"][0]]
            counts["generated" if plans else "skipped"] += 1
            counts["proposals"] += len(plans)
        for source in (PANEL, PANEL.with_name("2026-12-19-choice-transfer.json")):
            for scene in json.loads(source.read_text(encoding="utf-8")):
                for n, act in enumerate(scene["actions"]):
                    result = await read(f"{scene['id']}.{n + 1}", act)
                    label = scene["expected"][n]
                    archive[label] += 1
                    if result["plans"]:
                        archive[f"{label}_generated"] += 1
                        archive["proposals"] += len(result["plans"])
        if before != await brain.store.get_expectation_state("demo"):
            raise AssertionError("drafts changed memory")
        await deliver(brain, 20, EVENTS[3])
        timeline.append(await read("phone", PHONE_PLAN))
    finally:
        await brain.shutdown()
    return dict(action=PHONE_PLAN, timeline=timeline, panels=panels, archive=archive)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "demo.db")), ensure_ascii=False, indent=2))
