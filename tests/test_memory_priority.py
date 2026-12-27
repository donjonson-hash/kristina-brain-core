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
async def session(folder, clock=None, *, criteria=False):
    clock = clock or FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC))
    engine = BrainEngine(AsyncSQLiteStateStore(folder / "test.db"), profile=replace(PROFILE, memory_criteria=criteria),
                         clock=clock)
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


async def feedback(brain, first=0.58, second=0.52, *, later=True):
    if later:
        brain.clock.advance(minutes=1)
    await event(brain, "freshE", "Мы перенесли вечернее чтение.", first)
    await event(brain, "freshM", "Мы перенесли утреннее чтение.", second)


async def test_same_scores_can_choose_or_abstain_with_the_same_fixed_control(tmp_path):
    choices = []
    for i, (a, b, x, y) in enumerate(((0.87, 0.63, 0.58, 0.52), (0.93, 0.57, 0.5203, 0.5803))):
        folder = tmp_path / str(i)
        folder.mkdir()
        async with session(folder, criteria=True) as brain:
            initial = await seed(brain, a, b)
            assert initial["selected"] == "privateE" and initial["criteria"]["required_lead"] == 0.05
            assert await rest(brain) == initial
            await feedback(brain, x, y)
            choices.append(await rest(brain))
    preferred, unresolved = choices
    assert preferred["scores"] == unresolved["scores"]
    assert preferred["selected"] == "privateE" and unresolved["status"] == "unresolved"
    assert all(c["criteria"]["fixed_rule"]["status"] == "unresolved" for c in choices)


async def test_outcome_commits_only_once_and_can_be_unlearned_after_restart(tmp_path):
    async with session(tmp_path, criteria=True) as brain:
        await seed(brain)
        await feedback(brain)
        clock = brain.clock
    async with session(tmp_path, clock, criteria=True) as a, session(tmp_path, clock, criteria=True) as b:
        clock.advance(hours=1)
        ticks = await asyncio.gather(a.heartbeat_tick(SCOPE), b.heartbeat_tick(SCOPE))
        for tick in ticks:
            report = tick["memory"]["priority"]["criteria"]
            assert report["required_lead"] == 0.035 and report["favorable"] == 1
        before = await a.store.get_expectation_state(SCOPE)
        assert len(before["private_outcomes"]) == 1
        await a.preview_proactive(SCOPE, variants=[{"name": "tomorrow", "hours_ahead": 24}])
        await rest(b)
        assert await a.store.get_expectation_state(SCOPE) == before
        assert "criteria" not in (await a.heartbeat_tick("other"))["memory"]["priority"]
    async with session(tmp_path, clock, criteria=True) as brain:
        assert (await rest(brain))["criteria"]["required_lead"] == 0.035
        source = await brain.memory_source(SCOPE, source_id="freshM")
        await brain.interpret_memory(SCOPE, interpretation=MemoryInterpretation(
            source_id="freshM", source_revision=source["source"]["revision"], expected_version=1,
            interpretation_id="withdraw", meaning_id=None, zone="emotional",
        ))
        report = (await rest(brain))["criteria"]
        assert report["required_lead"] == 0.05 and report["last_outcome"] is None
        assert "private_outcomes" not in await brain.store.get_expectation_state(SCOPE)


@pytest.mark.parametrize("case", ["same_time", "missing", "two_on_one_side", "boundary", "no_choice", "split"])
async def test_incomplete_or_ambiguous_credit_has_no_effect(tmp_path, case):
    async with session(tmp_path, criteria=True) as brain:
        await seed(brain, 0.8 if case == "no_choice" else 0.9, 0.8 if case == "no_choice" else 0.6)
        if case in ("missing", "split"):
            brain.clock.advance(minutes=1)
            await event(brain, "freshE", "Мы перенесли вечернее чтение.", 0.95)
            if case == "split":
                await rest(brain)
                brain.clock.advance(minutes=1)
                await event(brain, "freshM", "Мы перенесли утреннее чтение.", 0.2)
        else:
            await feedback(brain, 0.57 if case == "boundary" else 0.9, later=case != "same_time")
            if case == "two_on_one_side":
                await event(brain, "extra", "Мы закрыли вечернее чтение.", 0.9)
        report = (await rest(brain))["criteria"]
        assert report["last_outcome"] is None and report["required_lead"] == 0.05


async def test_disable_does_not_prevent_removal_of_invalidated_lessons(tmp_path):
    async with session(tmp_path, criteria=True) as brain:
        await seed(brain)
        await feedback(brain)
        assert (await rest(brain))["criteria"]["favorable"] == 1
        clock = brain.clock
    async with session(tmp_path, clock) as brain:
        await retract(brain, "privateE")
        choice = await rest(brain)
        assert "criteria" not in choice
        state = await brain.store.get_expectation_state(SCOPE)
        assert "private_outcomes" not in state and "private_comparison" not in state


async def test_reset_during_feedback_drops_both_the_choice_and_its_lesson(tmp_path, monkeypatch):
    async with session(tmp_path, criteria=True) as brain:
        await seed(brain)
        await feedback(brain)
        commit = brain.store.commit_expectation_state
        intercepted = False

        async def interrupt(scope, payload, **kw):
            nonlocal intercepted
            if not intercepted and payload.get("private_outcomes"):
                intercepted = True
                await brain.clear_expectations(SCOPE)
            return await commit(scope, payload, **kw)

        monkeypatch.setattr(brain.store, "commit_expectation_state", interrupt)
        choice = await rest(brain)
        assert intercepted and choice["status"] == "none" and "criteria" not in choice
        state = await brain.store.get_expectation_state(SCOPE) or {}
        assert not {"private_outcomes", "private_comparison", "private_priority"} & state.keys()
