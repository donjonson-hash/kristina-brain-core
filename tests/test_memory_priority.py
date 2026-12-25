"""One opportunity to compare, without creating a job or revealing the private choice."""
import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
)
from kristina_brain.appraisal import Appraisal
from kristina_brain.mcp_server import BrainMCPServer
from kristina_brain.memory_priority import choose

SCOPE = "writer:reader"
PROFILE = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                  memory_reappraisal=True, memory_reflection=True, memory_revisit=True,
                  memory_desire=True, memory_priority=True)


@asynccontextmanager
async def session(folder, clock=None):
    clock = clock or FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC))
    engine = BrainEngine(AsyncSQLiteStateStore(folder / "test.db"), profile=PROFILE, clock=clock)
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def event(brain, key, text, rating):
    emotion = "warmth" if rating > 0 else "frustration" if rating < 0 else "neutral"
    await brain.ingest_message(
        scope_id=SCOPE, event_id=key, user_input=text, memory_cues=["reading"],
        explicit_appraisal=Appraisal(emotion, abs(rating) or 0.5, text, "keep", "reading", ""),
    )
    await brain.record_memory_source(SCOPE, source=MemorySource(
        observer_id="writer", author_id="reader", channel="observation", event_id=key,
        source_id=key, kind="confirmed", occurred_at=brain.clock.now_utc(),
    ))
    brain.clock.advance(minutes=5)


async def rest(brain):
    brain.clock.advance(hours=1)
    tick = await brain.heartbeat_tick(SCOPE)
    assert "reservation_id" not in tick
    return tick["memory"]["priority"]


async def pair(brain, key, subject, rating):
    await event(brain, key + ".old", f"Мы открыли {subject} чтение.", rating)
    await event(brain, key, f"Мы отменили {subject} чтение.", -0.5)
    await event(brain, key + ".new", f"Мы не отменили {subject} чтение.", 0)
    assert (await rest(brain))["status"] == "defer"


async def seed(brain, first=0.9, second=0.6):
    await pair(brain, "privateE", "вечернее", first)
    await pair(brain, "privateM", "утреннее", second)
    return await rest(brain)


async def retract(brain, key):
    origin = await brain.memory_source(SCOPE, source_id=key)
    await brain.interpret_memory(SCOPE, interpretation=MemoryInterpretation(
        source_id=key, source_revision=origin["source"]["revision"], expected_version=2,
        interpretation_id="withdraw", meaning_id=None, zone="emotional",
    ))


def test_no_tiebreak_by_id_or_position_at_three_way_boundary():
    records = [{"source_id": k, "status": "intend",
                "decisions": [{"score": v, "experience": 0.2, "without_experience": "wish"}]}
               for k, v in (("z", 0.25), ("b", 0.2), ("a", 0.15))]
    assert choose(records) == choose(records[::-1])
    assert choose(records)["status"] == "unresolved"
    records[0]["decisions"][0]["score"] += 0.00000001
    assert choose(records)["selected"] == "z"


@pytest.mark.parametrize("bad", [True, "yes", 1])
def test_priority_cannot_bypass_the_desire_gate(bad):
    with pytest.raises(ValueError, match="memory_priority"):
        replace(DEFAULT_PROFILE, memory_priority=bad)


async def test_restart_and_competing_ticks_spend_previous_focus_once(tmp_path):
    async with session(tmp_path) as brain:
        choice = await seed(brain)
        assert choice["selected"] == "privateE" and choice["postponed"] == ["privateM"]
        assert choice["without_experience"]["status"] == "none"
        clock = brain.clock
    async with session(tmp_path, clock) as first, session(tmp_path, clock) as second:
        await event(first, "evening.change", "Мы перенесли вечернее чтение.", -0.6)
        await event(first, "morning.change", "Мы перенесли утреннее чтение.", 0.9)
        clock.advance(hours=1)
        ticks = await asyncio.gather(first.heartbeat_tick(SCOPE), second.heartbeat_tick(SCOPE))
        assert all(t["memory"]["priority"]["selected"] == "privateM" for t in ticks)
        state = await first.store.get_expectation_state(SCOPE)
        assert state["private_priority"] == "privateM"
        for wish in state["private_desires"]:
            assert wish["decision_count"] == 2
            decision = wish["decisions"][-1]
            assert len(decision["evidence"]) == 2
            if wish["source_id"] == "privateE":
                assert decision["compared_new_sources"] == ["evening.change"]
                assert decision["experience_change"] < 0
            else:
                assert decision["compared_new_sources"] == [] and "experience_change" not in decision
        await first.preview_proactive(SCOPE, variants=[{"name": "future", "hours_ahead": 4}])
        assert (await rest(second))["selected"] == "privateM"
        assert state == await second.store.get_expectation_state(SCOPE)
        assert not await first.intentions.list_for_scope(SCOPE)
        assert not (await first.goals(SCOPE))["active"]


async def test_same_instant_cannot_promote_an_older_wish_during_birth(tmp_path):
    async with session(tmp_path) as brain:
        await pair(brain, "privateE", "вечернее", 0.9)
        assert (await rest(brain))["selected"] == "privateE"
        await pair(brain, "privateM", "утреннее", 0.6)
        state = await brain.store.get_expectation_state(SCOPE)
        assert "private_priority" not in state
        assert (await brain.heartbeat_tick(SCOPE))["memory"]["priority"]["status"] == "defer"
        assert state == await brain.store.get_expectation_state(SCOPE)


async def test_tie_spends_no_comparison_and_can_be_reopened(tmp_path):
    async with session(tmp_path) as brain:
        choice = await seed(brain, 0.8074, 0.8)
        assert choice["status"] == "unresolved" and choice["lead"] == 0
        assert (await rest(brain)) == choice
        await event(brain, "fresh", "Мы перенесли вечернее чтение.", -0.8)
        assert (await rest(brain))["selected"] == "privateM"
        state = await brain.store.get_expectation_state(SCOPE)
        assert all(not w["decisions"][-1]["compared_new_sources"] for w in state["private_desires"])


async def test_withdrawal_releases_slot_and_reset_clears_all(tmp_path):
    async with session(tmp_path) as brain:
        await seed(brain)
        await retract(brain, "privateE")
        choice = await rest(brain)
        assert choice["selected"] == "privateM" and "privateE" not in str(choice)
        await brain.clear_expectations(SCOPE)
        assert (await rest(brain))["status"] == "none"
        assert "private_priority" not in (await brain.store.get_expectation_state(SCOPE) or {})


async def test_partial_evidence_cannot_award_focus_or_prevent_retraction(tmp_path):
    async with session(tmp_path) as brain:
        await seed(brain)
        for i in range(14):
            await event(brain, f"duplicate{i}", "Мы открыли утреннее чтение.", 0.8)
        await retract(brain, "privateE")
        assert (await rest(brain)) == {"status": "defer", "reason": "evidence_limit"}
        state = await brain.store.get_expectation_state(SCOPE)
        assert "private_priority" not in state
        assert [r["source_id"] for r in state["private_desires"]] == ["privateM"]


async def test_private_report_is_not_a_model_tool_result(tmp_path):
    async with session(tmp_path) as brain:
        await seed(brain)
        response = await BrainMCPServer(brain).handle_rpc({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "brain_decide_proactive", "arguments": {"scope_id": SCOPE}},
        })
        text = response["result"]["content"][0]["text"]
        assert "effective_decision" in json.loads(text)
        assert "privateE" not in text and "privateM" not in text and "without_experience" not in text
