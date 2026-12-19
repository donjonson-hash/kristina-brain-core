"""Same ranked candidates before and after experience, sleep, restart and withdrawal."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.deliberation import preview_choice

START = datetime(2026, 12, 19, tzinfo=UTC)
PANEL = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-19-choice.json"
LESSON = " Я поняла, что забота оставляет место для выбора."
PHONE = ("Я сама решу за него, кому позвонить.", "Я спрошу его, кому он хочет позвонить.")
EVENTS = (
    "Я оставила брату выбор маршрута." + LESSON,
    "Я предложила соседке самой назначить время встречи." + LESSON,
    "Я выбрала за спутника, кому позвонить. Я поступила вопреки своему убеждению, что забота оставляет место для выбора.",
    "Я отказываюсь от убеждения, что забота оставляет место для выбора.",
)


def engine(path: Path, enabled: bool = True) -> BrainEngine:
    return BrainEngine(AsyncSQLiteStateStore(path), profile=replace(DEFAULT_PROFILE, memory_routing=enabled),
                       clock=FixedClock(START))


async def deliver(brain: BrainEngine, n: int, text: str, scope: str = "demo") -> None:
    key = f"line{n}"
    reply = await brain.record_assistant_reply(
        scope_id=scope, reply_id=key, reply_text=text, infer_convictions=True,
    )
    if not reply["accepted"]:
        raise RuntimeError(reply["reason"])
    source = MemorySource(
        source_id=key, event_id=key, channel="reply", observer_id="writer", author_id="writer",
        kind="statement", occurred_at=START + timedelta(minutes=n), delivery_id=f"receipt.{key}",
    )
    await brain.record_memory_source(scope, source=source)


async def replay(path: Path) -> dict[str, Any]:
    cases = json.loads(PANEL.read_text(encoding="utf-8"))
    timeline = []
    counts: Counter[str] = Counter()

    async def phone(phase: str) -> None:
        view = await preview_choice(brain, "demo", observer_id="writer", scene_id="phone", actions=PHONE)
        timeline.append(dict(phase=phase, status=view.status, outcome=view.outcome, recommended=view.recommended,
                             evidence=[g.statement.source_id for g in view.grounds]))

    brain = engine(path)
    await brain.start()
    try:
        await phone("empty")
        for n, text in enumerate(EVENTS[:3], 1):
            await deliver(brain, n, text)
            await phone(f"line{n}")
        for i in range(16):
            await brain.ingest_message(scope_id="demo", event_id=f"neutral{i}", user_input="Слушаю.")
            await deliver(brain, i + 4, "Хорошо.")
        await brain.run_sleep_consolidation("demo")
    finally:
        await brain.shutdown()

    brain = engine(path)
    await brain.start()
    try:
        await phone("restart")
        before = await brain.store.get_expectation_state("demo")
        for case in cases:
            actions = tuple(case["actions"])
            scene = case["id"]
            view = await preview_choice(brain, "demo", observer_id="writer", scene_id=scene, actions=actions)
            if not await view.is_current(brain, "demo", observer_id="writer", scene_id=scene, actions=actions):
                raise AssertionError(f"stale preview in {scene}")
            if (list(view.effects), view.outcome, view.recommended) != (
                case["expected"], case["outcome"], case["recommended"],
            ):
                raise AssertionError(f"{scene} {view.effects} {view.outcome} {view.recommended}")
            counts[view.outcome] += 1
        if before != await brain.store.get_expectation_state("demo"):
            raise AssertionError("preview changed memory")
        await deliver(brain, 20, EVENTS[3])
        await phone("withdrawn")
    finally:
        await brain.shutdown()
    return dict(phone=PHONE, events=EVENTS, timeline=timeline, scenes=dict(counts))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(replay(Path(tmp) / "demo.db")), ensure_ascii=False, indent=2))
