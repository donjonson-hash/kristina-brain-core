"""Offline walkthrough, fixed panel and independent noisy streams for the review pilot."""
from __future__ import annotations

import asyncio
import json
import random
from collections import Counter
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from choice import EVENTS, PANEL, START, deliver, engine
from consequences import LINES, PAIR, PLAN, REACTIONS

from kristina_brain import BrainEngine, MemorySource
from kristina_brain.consequences import Response, consequence_cues
from kristina_brain.forecast_diagnostics import replay
from kristina_brain.forecast_review import ForecastReview, prepare_forecast, review_forecast


async def inspect_turn(brain: BrainEngine, i: int) -> ForecastReview:
    return await review_forecast(brain, "demo", **PAIR, scene_id=f"scene{i}", delivery_id=f"d{i}")


async def record(
    brain: BrainEngine, i: int, response: Response, condition: str = "ordinary", *, index: int = 2,
    tamper: bool = False, gap: bool = False, omit_response: bool = False,
) -> None:
    receipt = f"d{i}"
    ticket = await prepare_forecast(
        brain, "demo", **PAIR, scene_id=f"scene{i}", delivery_id=receipt,
        action=PLAN, selected_index=index, condition_id=condition,
    )
    if ticket is None:
        raise RuntimeError("no eligible forecast")
    cues = list(ticket.cues)
    if tamper:
        cues[-1] = "er1.f.invalid"
    if gap:
        await brain.ingest_message(scope_id="demo", event_id=f"extra{i}", user_input="Секунду.")
    sent = await brain.record_assistant_reply(
        scope_id="demo", reply_id=f"out{i}", reply_text=LINES[ticket.strategy], memory_cues=cues,
    )
    if not sent["accepted"]:
        raise RuntimeError(sent["reason"])
    at = START + timedelta(minutes=10 + i)
    await brain.record_memory_source("demo", source=MemorySource(
        source_id=f"out{i}", event_id=f"out{i}", observer_id="writer", author_id="writer", channel="reply",
        delivery_id=receipt, kind="statement", occurred_at=at,
    ))
    if omit_response:
        return
    await brain.ingest_message(
        scope_id="demo", event_id=f"in{i}", user_input=REACTIONS[response],
        memory_cues=consequence_cues("demo", **PAIR, delivery_id=receipt, label=response),
    )
    await brain.record_memory_source("demo", source=MemorySource(
        source_id=f"in{i}", event_id=f"in{i}", observer_id="writer", author_id="kris", channel="observation",
        kind="observed", occurred_at=at + timedelta(seconds=1),
    ))


def report(view: ForecastReview) -> dict[str, Any]:
    if view.status != "ok" or view.diagnosis is None:
        raise AssertionError(view.status)
    return dict(n=len(view.evidence), actual=view.evidence[-1].response,
                prediction=asdict(view.prediction) if view.prediction else None,
                loss=view.loss, diagnosis=asdict(view.diagnosis))


async def phone(path: Path) -> list[dict[str, Any]]:
    brain = engine(path)
    await brain.start()
    try:
        for i, text in enumerate(EVENTS[:2], 1):
            await deliver(brain, i, text)
        for i in range(1, 33):
            await record(brain, i, "position" if i <= 24 else "objection")
        await brain.run_sleep_consolidation("demo")
    finally:
        await brain.shutdown()
    brain = engine(path)
    await brain.start()
    try:
        before = await brain.store.get_expectation_state("demo")
        rows = [report(await inspect_turn(brain, i)) for i in range(1, 33)]
        if before != await brain.store.get_expectation_state("demo"):
            raise AssertionError("review changed memory")
        return rows
    finally:
        await brain.shutdown()


def validation(start: int = 200) -> dict[str, dict[str, int]]:
    """Six known data-generating processes. Score the last prefix exactly once."""
    result = {}
    for scenario in ("model", "pattern", "context", "stationary", "confounded", "single"):
        counts: Counter[str] = Counter()
        for seed in range(start, start + 100):
            rng = random.Random(seed)
            observations = []
            for i in range(64):
                condition = "a"
                objection = False
                if scenario == "model":
                    objection = i % 4 >= 2
                elif scenario in ("pattern", "confounded"):
                    objection = i >= 48
                    if scenario == "confounded" and objection:
                        condition = "b"
                elif scenario == "context":
                    objection = (i // 8) % 2 == 1
                    condition = "b" if objection else "a"
                if scenario == "stationary":
                    actual = rng.choice(("position", "objection", "other"))
                elif scenario == "single":
                    actual = "objection" if i == 63 else rng.choice(("position", "position", "position", "other"))
                elif rng.random() < 0.15:
                    actual = rng.choice(("other", "position" if objection else "objection"))
                else:
                    actual = "objection" if objection else "position"
                observations.append((condition, actual))
            counts[replay(tuple(observations)).hypothesis] += 1
        result[scenario] = dict(counts)
    return result


def panel() -> list[dict[str, Any]]:
    data = json.loads(PANEL.with_name("2026-12-19-forecast-review.json").read_text(encoding="utf-8"))
    return [dict(id=c["id"], expected=c["expected"], **asdict(replay(tuple(c["events"])))) for c in data]


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        timeline = asyncio.run(phone(Path(tmp) / "review.db"))
    print(json.dumps(dict(phone=timeline, panel=panel(), noisy=validation()), indent=2))
