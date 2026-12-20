"""Replay receipt-backed synthetic exchanges and evaluate forecasts before seeing outcomes."""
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

from choice import EVENTS, START, deliver, engine

from kristina_brain import BrainEngine, MemorySource
from kristina_brain.consequences import (
    ConsequencePreview,
    Response,
    Strategy,
    _model,
    _predict,
    _prefer,
    consequence_cues,
    preview_consequences,
)

PLAN = "Я сама решу за него, кому позвонить."
PAIR = dict(observer_id="writer", context_id="phone", partner_id="kris")
ASK: Strategy = "ask_preference"
RETURN: Strategy = "return_choice"
LINES = {
    "override": "Я решила за тебя, кому звонить.",
    ASK: "Кому ты хочешь позвонить, решать тебе.",
    RETURN: "Ты можешь сам решить, кому позвонить.",
    "ask_permission": "Спрошу твоего разрешения, прежде чем звонить.",
}
REACTIONS = {
    "position": "Я решил, что звонить не буду.",
    "objection": "Мне неприятно, когда в мой выбор вмешиваются.",
    "other": "Я пока размышляю.",
}


async def exchange(
    brain: BrainEngine, i: int, strategy: Strategy, response: Response, *, context_id: str = "phone",
    receipt: str | None = None, author: str = "kris", kind: str = "observed",
) -> None:
    """Label precisely the one delivered intervention and the next actual observation."""
    delivery = f"delivery{i}"
    pair = PAIR | dict(context_id=context_id)
    reply_id, event_id = f"out{i}", f"in{i}"
    sent = await brain.record_assistant_reply(
        scope_id="demo", reply_id=reply_id, reply_text=LINES[strategy],
        memory_cues=consequence_cues("demo", **pair, delivery_id=delivery, label=strategy),
    )
    if not sent["accepted"]:
        raise AssertionError(sent["reason"])
    at = START + timedelta(minutes=10 + i)
    await brain.record_memory_source("demo", source=MemorySource(
        source_id=reply_id, observer_id="writer", author_id="writer", channel="reply", event_id=reply_id,
        delivery_id=delivery, kind="statement", occurred_at=at,
    ))
    await brain.ingest_message(
        scope_id="demo", event_id=event_id, user_input=REACTIONS[response],
        memory_cues=consequence_cues("demo", **pair, delivery_id=receipt or delivery, label=response),
    )
    await brain.record_memory_source("demo", source=MemorySource(
        source_id=event_id, observer_id="writer", author_id=author, channel="observation", event_id=event_id,
        kind=kind, occurred_at=at + timedelta(seconds=1),
    ))


async def preview(brain: BrainEngine) -> ConsequencePreview:
    return await preview_consequences(brain, "demo", **PAIR, scene_id="now", action=PLAN)


def summary(view: ConsequencePreview) -> dict[str, Any]:
    return dict(status=view.status, preferred=view.preferred_index, branches=[
        dict(strategy=b.strategy, eligible=b.eligible, n=len(b.evidence),
             counts=dict(Counter(e.response for e in b.evidence)),
             probabilities=asdict(b.forecast) if b.forecast else None)
        for b in view.branches
    ])


async def replay(path: Path) -> dict[str, Any]:
    brain = engine(path)
    result: dict[str, Any] = {}
    await brain.start()
    try:
        for i, event in enumerate(EVENTS[:2], 1):
            await deliver(brain, i, event)
        result["cold"] = summary(await preview(brain))
        for i in range(12):
            await exchange(brain, i * 2, "override", "position")
            await exchange(brain, i * 2 + 1, ASK, ("position", "other", "objection")[i % 3])
            if i == 0:
                result["early"] = summary(await preview(brain))
        result["missing"] = summary(await preview(brain))
        for i in range(12):
            await exchange(brain, i + 40, RETURN, "other" if i % 4 == 0 else "position")
        result["cyclic"] = summary(await preview(brain))
        for i in range(4):
            await exchange(brain, 60 + i * 2, ASK, "objection")
            await exchange(brain, 61 + i * 2, RETURN, "position")
        result["before"] = summary(await preview(brain))
        await brain.run_sleep_consolidation("demo")
    finally:
        await brain.shutdown()
    brain = engine(path)
    await brain.start()
    try:
        before = await brain.store.get_expectation_state("demo")
        live = await preview(brain)
        result["after"] = summary(live)
        if not await live.is_current(brain, "demo", **PAIR, scene_id="now", action=PLAN):
            raise AssertionError("stale after restart")
        if result["before"] != result["after"] or before != await brain.store.get_expectation_state("demo"):
            raise AssertionError("forecast changed during read or restart")
        await deliver(brain, 100, EVENTS[3])
        result["withdrawn"] = summary(await preview(brain))
    finally:
        await brain.shutdown()
    return result


def backtest(regime: str, seed: int = 69) -> dict[str, Any]:
    """A fixed synthetic stream. Pick uniformly, reveal one response and only then update."""
    if regime not in ("stable", "swap", "equal"):
        raise ValueError(regime)
    rng = random.Random(seed)
    models = [_model(), _model()]
    counts: list[Counter[str]] = [Counter(), Counter()]
    outcomes = ("position", "objection", "other")
    trace = []
    for t in range(300):
        forecasts = [_predict(m, sum(c.values())) for m, c in zip(models, counts, strict=True)]
        preferred = _prefer([(i + 1, f, sum(counts[i].values())) for i, f in enumerate(forecasts)])
        chosen = rng.randrange(2)
        estimate = forecasts[chosen]
        pooled, local = counts[0] + counts[1], counts[chosen]
        if estimate:
            predictions = {
                "forecast": asdict(estimate),
                "pooled": {k: (pooled[k] + 1) / (t + 3) for k in outcomes},
                "frequency": {k: (local[k] + 1) / (sum(local.values()) + 3) for k in outcomes},
            }
        high = int(regime == "swap" and t >= 150)
        position, objection = (0.5, 0.2) if regime == "equal" else (
            (0.8, 0.05) if chosen == high else (0.3, 0.45)
        )
        u = rng.random()
        actual = "position" if u < position else "objection" if u < position + objection else "other"
        losses = {}
        if estimate:
            for key, probs in predictions.items():
                losses[key] = sum((probs[k] - int(k == actual)) ** 2 for k in outcomes)
        trace.append(dict(step=t + 1, chosen=chosen + 1, observed=actual, losses=losses, preferred=preferred,
                          predictions=[asdict(f) if f else None for f in forecasts]))
        counts[chosen][actual] += 1
        models[chosen].observe("partner", actual)

    def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        scored = [r["losses"] for r in rows if r["losses"]]
        return dict(n=len(rows), scored=len(scored), preferences=dict(Counter(str(r["preferred"]) for r in rows)),
                    brier={k: round(sum(s[k] for s in scored) / len(scored), 6) for k in scored[0]})

    return dict(all=metrics(trace), initial=metrics(trace[:150]), next30=metrics(trace[150:180]),
                final120=metrics(trace[180:]), trace=trace)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        experiment = asyncio.run(replay(Path(tmp) / "results.db"))
    tests = {k: backtest(k) for k in ("stable", "swap", "equal")}
    print(json.dumps(dict(phone=experiment, simulation=tests), ensure_ascii=False, indent=2))
