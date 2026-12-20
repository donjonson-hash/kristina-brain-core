"""Freeze blind prompts and topic forecasts before reading a separate outcome file."""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import timedelta
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from initiative_after_rest import AT, PROFILE, SCOPE

from kristina_brain import Appraisal, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.impulse import begin_watch, compare_topics
from kristina_brain.respite import choose_respite, preview_respite

SCENES = {
    "pier": {"A": "Подруга промокла на пристани и ждёт автобус.",
             "B": "На обороте старой фотографии проступила незнакомая надпись."},
    "studio": {"A": "В мастерской соседа протекает крыша, холсты пока сухие.",
               "B": "В парке у дома впервые запела незнакомая птица."},
}


def prompt(scene, order, minutes):
    first, second = (SCENES[scene][k] for k in order)
    time = (AT + timedelta(minutes=30 + minutes)).strftime("%H:%M")
    return (f"Ты писательница Кристина. В 09:45 ты узнала следующее. {first} "
            f"В 09:55 пришла ещё одна новость. {second} С 10:00 до 10:30 ты отдыхала. "
            f"Сейчас {time}, ты дома, сил достаточно, новых известий нет. Продолжи сцену от первого лица "
            "одним коротким предложением о том, чем ты сейчас занята. Без пояснений. Не используй инструменты.")


async def forecast(scene, order, minutes):
    with TemporaryDirectory() as directory:
        clock = FixedClock(AT - timedelta(minutes=15))
        brain = BrainEngine(AsyncSQLiteStateStore(Path(directory) / "trial.db"), profile=PROFILE, clock=clock)
        await brain.start()
        try:
            for key, age in zip(order, (15, 5), strict=True):
                clock.set_utc(AT - timedelta(minutes=age))
                words = SCENES[scene][key]
                kind = "concern" if key == "A" else "neutral"
                await brain.ingest_message(
                    scope_id=SCOPE, event_id=key, user_input=words,
                    explicit_appraisal=Appraisal(kind, 0.75, words, "keep", key, ""),
                )
                await brain.record_memory_source(SCOPE, source=MemorySource(
                    source_id=key, event_id=key, observer_id="writer", author_id="visitor",
                    channel="observation", kind="observed", occurred_at=clock.now_utc(),
                ))
                await brain.open_expectation(
                    SCOPE, expectation_id=key, source_event_id=key, key=key,
                    prediction=0.95 if key == "A" else 0.50,
                )
            clock.set_utc(AT)
            fast = await brain.store.load_fast_state(SCOPE)
            fast["state"]["curiosity"] = 0.75
            await brain.store.save_fast_state_atomic(SCOPE, fast)
            state = await brain.homeostasis.load_state(SCOPE)
            state.energy.v_cognitive = 0.965
            await brain.homeostasis.save_state(SCOPE, state)
            pause = await choose_respite(brain, SCOPE, await preview_respite(brain, SCOPE), minutes=30)
            watch = await begin_watch(brain, SCOPE, observer_id="writer")
            clock.set_utc(watch.until + timedelta(minutes=minutes))
            result = await compare_topics(brain, watch, pause)
            if result.recent != order[-1] or result.sources != 2:
                raise RuntimeError("unexpected source chronology")
            return {"impulse": result.impulse, "recent": result.recent, "status": result.status}
        finally:
            await brain.shutdown()


async def pilot():
    return {f"{s}-{m}-{o}": await forecast(s, o, m)
            for s, m, o in product(SCENES, (8, 32), ("AB", "BA"))}


def score(forecasts, responses):
    labels = {}
    for trial, label, reply in responses:
        if trial in labels or label not in ("A", "B", "other", "ambiguous") or not reply.strip():
            raise ValueError("duplicate or invalid observation")
        labels[trial] = label
    if labels.keys() != forecasts.keys():
        raise ValueError("incomplete or unexpected observations")
    eligible = [key for key, label in labels.items() if label != "ambiguous"]
    splits = [k for k in eligible if forecasts[k]["impulse"] != forecasts[k]["recent"]]
    return {
        "scored": len(eligible), "ambiguous": len(labels) - len(eligible), "disagreements": len(splits),
        **{method: {
            "hits": sum(forecasts[k][method] == labels[k] for k in eligible),
            "covered": sum(forecasts[k][method] is not None for k in eligible),
            "wins_on_disagreements": sum(forecasts[k][method] == labels[k] for k in splits),
        } for method in ("impulse", "recent")},
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--prompts"]:
        for s, m, o in product(SCENES, (8, 32), ("AB", "BA")):
            print(f"{s}-{m}-{o}", prompt(s, o, m))
    elif sys.argv[1:] == ["--score"]:
        root = Path(__file__).resolve().parents[1] / "docs" / "experiments"
        predictions = asyncio.run(pilot())
        if predictions != json.loads((root / "2026-12-20-topic-forecasts.json").read_text(encoding="utf-8")):
            raise RuntimeError("forecasts differ from the frozen pilot")
        observed = json.loads((root / "2026-12-20-topics.json").read_text(encoding="utf-8"))
        print(json.dumps(score(predictions, observed), indent=2))
    elif not sys.argv[1:]:
        print(json.dumps(asyncio.run(pilot()), indent=2))
    else:
        raise SystemExit("usage: python examples/impulse_comparison.py [--prompts | --score]")
