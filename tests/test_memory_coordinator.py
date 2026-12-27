"""The same SQLite state can change private focus while leaving outreach alone."""
import shutil
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource

NOW = datetime(2026, 1, 10, 1, tzinfo=UTC)
SCOPE = "writer:one"
TARGET = {"subject": "book", "relation": "status", "value": "complete"}


@asynccontextmanager
async def session(path, enabled=True):
    profile = replace(DEFAULT_PROFILE, memory_routing=True, memory_coordinator=enabled, timezone="UTC")
    engine = BrainEngine(AsyncSQLiteStateStore(path), profile=profile, clock=FixedClock(NOW))
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def register(engine, event, *, own=False):
    if own:
        await engine.record_assistant_reply(scope_id=SCOPE, reply_id=event, reply_text="An unpublished detail.")
    else:
        await engine.ingest_message(scope_id=SCOPE, event_id=event, user_input="A private note.", memory_cues=["book"])
    await engine.record_memory_source(SCOPE, source=MemorySource(
        source_id=f"src.{event}", event_id=event, observer_id="writer", occurred_at=NOW,
        author_id="writer" if own else "guest", kind="statement" if own else "observed",
        channel="reply" if own else "observation", delivery_id="receipt" if own else None,
    ))


async def test_ready_intention_changes_private_focus_not_quiet_hours(tmp_path):
    seed = tmp_path / "seed.db"
    async with session(seed) as engine:
        await register(engine, "draft", own=True)
        await engine.remember_intention(SCOPE, reply_id="draft", topic="book", target=TARGET,
                                        intention_id="finish", not_before_tick=5)
        await engine.run_sleep_consolidation(scope_id=SCOPE)
    ticks = []
    for tick in (4, 5):
        path = tmp_path / f"copy{tick}.db"
        shutil.copyfile(seed, path)
        async with session(path) as engine:
            ticks.append(await engine.heartbeat_tick(SCOPE, memory_tick=tick, commit_proactive_send=True))
            assert "reservation_id" not in ticks[-1]
            assert ticks[-1]["effective_decision"]["action"] == "none"
            assert "unpublished" not in str(ticks[-1]["memory"])
            if tick == 5:
                await register(engine, "cancel")
                await engine.resolve_intention_memory(
                    SCOPE, intention_id="finish", event_id="cancel", outcome="withdrawn",
                )
                packet = await engine.recall_memory(SCOPE, tick=6, cues=["book"])
                assert packet["coordination"]["reflection"]["action"] == "none"
    assert ticks[0]["effective_decision"] == ticks[1]["effective_decision"]
    assert ticks[0]["memory"]["coordination"]["reflection"]["action"] == "none"
    assert ticks[1]["memory"]["coordination"]["reflection"] == {
        "action": "revisit_intention", "intention_id": "finish", "source_id": "src.draft", "grounds": ["draft"],
    }


async def test_experience_keeps_counterexample_and_marks_insufficient_budget(tmp_path):
    path = tmp_path / "case.db"
    async with session(path) as engine:
        for n, outcome in enumerate(("occurred", "did_not_occur")):
            await register(engine, f"open{n}")
            await engine.open_expectation(SCOPE, expectation_id=f"p{n}", key="visit", source_event_id=f"open{n}")
            await register(engine, f"seen{n}")
            await engine.resolve_expectation(
                SCOPE, expectation_id=f"p{n}", outcome_event_id=f"seen{n}", outcome=outcome,
            )
        state = await engine.store.get_expectation_state(SCOPE)
        packet = await engine.recall_memory(SCOPE, cues=["visit"])
        assert packet == await engine.recall_memory(SCOPE, cues=["visit"])
        assert packet["coordination"]["reflection"] == {
            "action": "compare_outcomes", "grounds": ["seen1", "seen0"],
        }
        assert {r["origin"]["source_id"] for r in packet["working"]} == {"src.seen0", "src.seen1"}
        narrow = (await engine.recall_memory(SCOPE, cues=["visit"], limit=1))["coordination"]
        assert narrow["status"] == "partial" and "missing_counterexample" in narrow["reasons"]
        assert narrow["reflection"]["action"] == "defer"
        assert state == await engine.store.get_expectation_state(SCOPE)
        other = await engine.recall_memory("writer:two", cues=["visit"])
        assert other["coordination"]["status"] == "no_match" and not other["working"]
    # Change only the query on two copies. Same time, receipts, model state and policy.
    paired = []
    for cue in ("unrelated", "visit"):
        copy = tmp_path / f"{cue}.db"
        shutil.copyfile(path, copy)
        async with session(copy) as engine:
            paired.append(await engine.heartbeat_tick(SCOPE, memory_cues=[cue]))
    assert paired[0]["memory"]["coordination"]["reflection"]["action"] == "none"
    assert paired[1]["memory"]["coordination"]["reflection"]["action"] == "compare_outcomes"
    assert paired[0]["effective_decision"] == paired[1]["effective_decision"]
    async with session(path, enabled=False) as engine:
        old = await engine.recall_memory(SCOPE, cues=["visit"])
        assert "coordination" not in old and len(old["working"]) == 1


async def test_index_budget_scene_deduplication_and_revision_retry(tmp_path, monkeypatch):
    async with session(tmp_path / "index.db") as engine:
        for i in range(33):
            await register(engine, f"item{i}")
        await engine.observe_scene(SCOPE, event_id="item32", source="observed", facts=[TARGET])
        search = engine.store.find_memory_entries
        first = True

        async def race(*args, **kwargs):
            nonlocal first
            entries = await search(*args, **kwargs)
            if first:
                first = False
                await register(engine, "new")
            return entries

        monkeypatch.setattr(engine.store, "find_memory_entries", race)
        packet = await engine.recall_memory(SCOPE, cues=["book"], limit=2, probe=[TARGET])
        details = packet["coordination"]
        assert details["attempts"] == 2
        assert details["index"][0]["source_id"] == "src.new"
        assert len(details["index"]) == 32 and "index_limit" in details["reasons"]
        assert details["agents"]["short_term"]["selected"] == 1
        assert details["agents"]["long_term"]["selected"] == 1
        assert details["outside_working"] == 30
        assert len({r["source_id"] for r in packet["working"]}) == 2
        assert "private note" not in str(packet)


def test_string_does_not_enable_coordinator():
    with pytest.raises(ValueError):
        replace(DEFAULT_PROFILE, memory_coordinator="false")
