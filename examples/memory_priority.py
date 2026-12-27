"""Replay two competing private interests on temporary, isolated SQLite stores."""
import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.appraisal import Appraisal

PROFILE = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                  memory_reappraisal=True, memory_reflection=True, memory_revisit=True,
                  memory_desire=True, memory_priority=True)
SCOPE = "writer:reader"
TOPICS = {"evening": "вечернее чтение", "morning": "утреннее чтение"}


async def history(
    path, first, second, *, reverse=False, follow=None, enabled=True, criteria=False, outcomes=(), pause=False,
    timing=False, registration_hours=0, review_hours=0, arrival_hours=0, habit=False, topic_names=None,
    preference=False, values=False, background=0, background_at=3,
):
    profile = replace(PROFILE, memory_priority=enabled, memory_criteria=criteria, memory_pause=pause,
                      memory_timing=timing, memory_habit=habit, memory_preference=preference, memory_values=values)
    clock = FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC))
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=profile, clock=clock)
    rows = []
    await brain.start()
    try:
        async def observe(topic, verb, rating, registration_delay=0):
            name = f"{topic}.{len(rows)}.{clock.now_utc().strftime('%H%M')}"
            subject = "We have" if verb.isascii() else "Мы"
            text = f"{subject} {verb} {names[topic]}."
            emotion = "warmth" if rating > 0 else "frustration" if rating < 0 else "neutral"
            await brain.ingest_message(
                scope_id=SCOPE, event_id=name, user_input=text, memory_cues=["reading"],
                explicit_appraisal=Appraisal(emotion, abs(rating) or 0.5, text, "keep", "reading", ""),
            )
            occurred_at = clock.now_utc()
            clock.advance(hours=registration_delay)
            await brain.record_memory_source(SCOPE, source=MemorySource(
                observer_id="writer", author_id="reader", channel="observation", event_id=name,
                source_id=topic if verb == "отменили" else name, kind="confirmed", occurred_at=occurred_at,
            ))
            clock.advance(minutes=5)

        async def rest():
            clock.advance(hours=1)
            tick = await brain.heartbeat_tick(SCOPE)
            assert "reservation_id" not in tick
            state = await brain.store.get_expectation_state(SCOPE)
            wishes = {}
            for wish in state["private_desires"]:
                last = wish["decisions"][-1] if wish["decisions"] else None
                wishes[wish["source_id"]] = {"status": wish["status"], "decision": last}
            rows.append({"at": clock.now_utc().isoformat(), "wishes": wishes,
                         "priority": tick["memory"].get("priority"), "contact": tick["effective_decision"]})

        names = topic_names or TOPICS
        topics = list(names)
        if reverse:
            topics.reverse()
        for topic, rating in zip(topics, (first, second), strict=True):
            await observe(topic, "открыли", rating)
            await observe(topic, "отменили", -0.5)
            await observe(topic, "не отменили", 0)
            await rest()
        await rest()
        await rest()
        for index, (verb, ratings) in enumerate(outcomes):
            clock.advance(minutes=1)
            if index == background_at:
                for j in range(background):
                    await brain.ingest_message(
                        scope_id=SCOPE, event_id=f"meeting{j}", user_input=f"Встреча номер {j} прошла успешно.",
                        explicit_appraisal=Appraisal("curiosity", 1, "Радость", "keep", "meeting", ""),
                    )
                    clock.advance(minutes=1)
            for key, value in zip(topics, ratings, strict=True):
                if value is not None:
                    delayed = index == 0 and key == topics[1]
                    clock.advance(hours=arrival_hours if delayed else 0)
                    await observe(key, verb, value, registration_hours if delayed else 0)
            if index == 0:
                clock.advance(hours=review_hours)
            await rest()
        if outcomes:
            await rest()
        if follow:
            await observe(topics[0], "перенесли", -0.6)
            await rest()
            if follow == "return":
                await observe(topics[1], "перенесли", -1)
            else:
                await observe(topics[0], "закрыли", -1)
            await rest()
        assert not await brain.intentions.list_for_scope(SCOPE)
        assert not (await brain.goals(SCOPE))["active"]
        return rows
    finally:
        await brain.shutdown()


async def replay(folder):
    cases = {
        "return": (0.9, 0.6, {"follow": "return"}),
        "release": (0.9, 0.6, {"follow": "release"}),
        "swap_experience": (0.6, 0.9, {}),
        "swap_order": (0.6, 0.9, {"reverse": True}),
        "swap_topics": (0.9, 0.6, {"reverse": True}),
        "near": (0.8, 0.8, {}),
        "equal": (0.8074, 0.8, {}),
        "neither": (-0.8, -0.6, {}),
        "open": (-0.1, -0.1, {}),
        "off": (0.9, 0.6, {"follow": "return", "enabled": False}),
    }
    data = {key: await history(folder / (key + ".db"), a, b, **opts) for key, (a, b, opts) in cases.items()}
    assert all(t["contact"]["action"] == "none" for rows in data.values() for t in rows)
    assert all(rows[2]["wishes"] == rows[3]["wishes"] for rows in data.values())
    assert all(t["priority"] is None for t in data["off"])
    assert [t["contact"] for t in data["off"]] == [t["contact"] for t in data["return"]]
    assert [t["priority"]["selected"] for t in data["return"][2:]] == ["evening", "evening", "morning", "evening"]
    assert data["return"][4]["wishes"]["evening"]["status"] == "intend"
    assert data["return"][5]["wishes"]["morning"]["status"] == "wish"
    assert data["release"][-1]["wishes"]["evening"]["status"] == "release"
    assert not data["release"][-1]["wishes"]["evening"]["decision"]["compared_new_sources"]
    for case, winner in (("swap_experience", "morning"), ("swap_order", "evening"), ("swap_topics", "morning")):
        assert data[case][2]["priority"]["selected"] == winner
    assert data["equal"][2]["priority"]["lead"] == 0
    for case in ("equal", "near"):
        assert data[case][2]["priority"]["status"] == "unresolved"
    for case, status in (("neither", "release"), ("open", "wish")):
        assert data[case][2]["priority"]["status"] == "none"
        assert all(w["status"] == status for w in data[case][2]["wishes"].values())
    return data


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2, ensure_ascii=False))
