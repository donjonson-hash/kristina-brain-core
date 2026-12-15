"""Counterfactual checks for memory signals, their provenance and their limits."""
from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from kristina_brain import BrainEngine, FixedClock, PersonaProfile
from kristina_brain.expectations import ExpectationConflict
from kristina_brain.postgres_store import create_state_store

NOW = datetime(2026, 1, 1, 22, tzinfo=UTC)
HERE = {"subject": "party", "relation": "country", "value": "abroad"}
DRAFT = {"subject": "essay", "relation": "topic", "value": "voice"}
CALL = {"subject": "meeting", "relation": "format", "value": "telephone"}


@asynccontextmanager
async def session(path: Path | str, clock: FixedClock, *, enabled: bool = True) -> AsyncIterator[BrainEngine]:
    profile = PersonaProfile(persona_id="writer", display_name="Writer", memory_neurons=enabled)
    brain = BrainEngine(create_state_store(path), clock=clock, profile=profile)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def see(
    brain: BrainEngine, scope: str, key: str, *, cues: list[str], facts: list[dict[str, str]],
    episode: str | None = None, source: str = "observed",
) -> None:
    event = await brain.ingest_message(scope_id=scope, event_id=key, user_input="Private", affect_scope="soul")
    assert event["event_applied"]
    await brain.observe_scene(scope, event_id=key, source=source, cues=cues, facts=facts, episode_id=episode)


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_own_plan_wakes_without_input_after_sleep_but_cannot_speak_or_prove_success(
    tmp_path: Path, backend: str,
) -> None:
    if backend == "postgres" and not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    db = tmp_path / "plan.db" if backend == "sqlite" else os.environ["TEST_DATABASE_URL"]
    clock = FixedClock(NOW)
    a, b = (f"writer:{uuid4().hex}" for _ in range(2))
    async with session(db, clock) as brain:
        for scope in (a, b):
            await see(brain, scope, "call", cues=["voice"], facts=[CALL], episode="meeting")
            await see(brain, scope, "street", cues=[], facts=[HERE])
            reply = await brain.record_assistant_reply(scope_id=scope, reply_id="reply", reply_text="Private")
            assert reply["accepted"]
            if scope == a:
                await brain.remember_intention(
                    scope, reply_id="reply", intention_id="write", topic="voice", target=DRAFT,
                    not_before=NOW + timedelta(hours=10), requires=[HERE],
                )
                with pytest.raises(ExpectationConflict):
                    await brain.record_dream(scope, reply_id="reply", facts=[DRAFT])
            for i in range(36):
                await brain.ingest_message(scope_id=scope, event_id=f"noise-{i}", user_input="Private", affect_scope="soul")
            # Both dream they already finished the draft. Both request quiet until noon.
            await brain.record_assistant_reply(
                scope_id=scope, reply_id="night", reply_text="Private", pause_hours=14, is_proactive=True,
            )
            await brain.record_dream(scope, reply_id="night", facts=[DRAFT], cues=["voice"])
            await brain.run_sleep_consolidation(scope, affect_scope="soul")
        evening = (await brain.heartbeat_tick(a, affect_scope="soul"))["memory"]
        assert evening["attention"]["mode"] == "idle"
        assert [r["zone"] for r in evening["working"]] == ["scene"]

    clock.advance(hours=10)
    async with session(db, clock) as brain:
        graph = await brain.store.load_neural_graph(a)
        memory = await brain.store.get_expectation_state(a)
        before = await brain.store.get_proactive_schedule(a)
        result = await brain.heartbeat_tick(a, affect_scope="soul", commit_proactive_send=True)
        recall = result["memory"]
        assert recall["attention"]["mode"] == "revisit"
        assert recall["working"][0]["intention_id"] == "write"
        assert any(r.get("episode_id") == "meeting" and r["via"] == ["voice"] for r in recall["working"])
        assert "Private" not in str(recall)
        assert result["effective_decision"]["action"] == "none"
        assert before == await brain.store.get_proactive_schedule(a)
        assert (await brain.recall_memory(a, probe=[DRAFT]))["probe"]["status"] == "unknown"
        assert (await brain.heartbeat_tick(b, affect_scope="soul"))["memory"]["attention"]["mode"] == "idle"
        assert (await brain.recall_memory("soul"))["working"] == []
        assert graph == await brain.store.load_neural_graph(a)
        assert memory == await brain.store.get_expectation_state(a)
        assert (await brain.clear_expectations(a))["applied"]
        assert not (await brain.heartbeat_tick(a, affect_scope="soul"))["memory"]["working"]


async def test_only_independent_paired_encounters_strengthen_a_weak_route(tmp_path: Path) -> None:
    # A common cue occurs in the same number of records. Vary only the pairing
    # in the second encounter. A dream with that pairing must not train it.
    async with session(tmp_path / "plasticity.db", FixedClock(NOW)) as brain:
        for scope in ("single", "imagined", "twice"):
            for i in range(9):
                cues = ["station"]
                if i == 0 or (i == 1 and scope != "single"):
                    cues.append("bell")
                dream = i == 1 and scope == "imagined"
                await see(
                    brain, scope, f"stop-{i}", cues=cues, facts=[CALL],
                    episode=None if dream else f"visit-{i}", source="dream" if dream else "observed",
                )
            before = await brain.store.get_expectation_state(scope)
            view = await brain.recall_memory(scope, cues=["bell"], limit=16)
            linked = {row["event_id"] for row in view["working"] if row["reason"] == "linked"}
            assert ("stop-8" in linked) == (scope == "twice")
            assert (view["attention"]["inhibited"] > 0) == (scope != "twice")
            assert view == await brain.recall_memory(scope, cues=["bell"], limit=16)
            assert before == await brain.store.get_expectation_state(scope)

        # Retract the corroborating episode. No stale plastic weight may remain.
        await see(brain, "twice", "correction", cues=[], episode="visit-1",
                  facts=[{**CALL, "value": "letter", "replaces": "stop-1"}])
        revised = await brain.recall_memory("twice", cues=["bell"], limit=16)
        assert [row["event_id"] for row in revised["working"]] == ["stop-0"]


async def test_alias_collision_across_time_survives_attention_limit(tmp_path: Path) -> None:
    async with session(tmp_path / "people.db", FixedClock(NOW)) as brain:
        aliases = [{"subject": who, "relation": "alias", "value": "shared"} for who in ("host", "friend")]
        home = {"subject": "friend", "relation": "role", "value": "nurse"}
        owner = {"subject": "host", "relation": "role", "value": "innkeeper"}
        await see(brain, "story", "friends", cues=["bakery"], facts=[aliases[1], home], episode="school")
        await see(brain, "story", "pastry", cues=["bakery"], facts=[CALL], episode="visit")
        await see(brain, "story", "hotel", cues=[], facts=[aliases[0], owner])
        scan = await brain.recall_memory("story", cues=["shared"], limit=1)
        assert len(scan["working"]) == 1
        assert scan["attention"]["mode"] == "disambiguate"
        assert scan["attention"]["ambiguous"] == [{"alias": "shared", "candidates": ["friend", "host"]}]
        expanded = await brain.recall_memory("story", cues=["shared"])
        assert {r["event_id"] for r in expanded["working"]} == {"friends", "hotel"}
        mistaken = {**home, "subject": "host"}
        await see(brain, "story", "guess", cues=["shared"], source="hypothesis", facts=[mistaken])
        probe = await brain.recall_memory("story", cues=["shared"], probe=[mistaken], limit=1)
        assert probe["attention"]["mode"] == "verify"
        assert probe["probe"]["status"] == "contradicted" and probe["working"][0]["event_id"] == "hotel"
        assert (await brain.recall_memory("story", probe=[home], episode_id="school"))["probe"]["status"] == "verified"


async def test_auto_attention_is_opt_in_and_invalid_stimuli_cannot_consume_an_event(tmp_path: Path) -> None:
    db = tmp_path / "opt.db"
    async with session(db, FixedClock(NOW), enabled=False) as brain:
        await see(brain, "story", "call", cues=["voice"], facts=[CALL], episode="evening")
        assert "memory" not in await brain.heartbeat_tick("story")
        with pytest.raises(ValueError):
            await brain.ingest_message(scope_id="story", event_id="next", user_input="Private", memory_tick=True)
        with pytest.raises(ValueError):
            await brain.ingest_message(scope_id="story", event_id="next", user_input="Private", memory_cues=["free text"])
        result = await brain.ingest_message(scope_id="story", event_id="next", user_input="Private")
        assert result["event_applied"] and "memory" not in result
        assert (await brain.recall_memory("story", cues=["voice"]))["working"][0]["event_id"] == "call"

    async with session(db, FixedClock(NOW)) as brain:
        result = await brain.ingest_message(scope_id="story", event_id="wake", user_input="Private", memory_cues=["voice"])
        assert result["memory"]["attention"]["mode"] == "remember"
        assert result["memory"]["working"][0]["event_id"] == "call"


async def test_rehearsal_cannot_crowd_out_the_scene_or_age_into_evidence(tmp_path: Path) -> None:
    async with session(tmp_path / "repetition.db", FixedClock(NOW)) as brain:
        await see(brain, "story", "street", cues=[], facts=[HERE])
        await see(brain, "story", "cafe", cues=["two-cups"], facts=[CALL], episode="visit")
        for i in range(9):
            reply = f"reply-{i}"
            await brain.record_assistant_reply(scope_id="story", reply_id=reply, reply_text="Private")
            await brain.record_dream("story", reply_id=reply, facts=[DRAFT], cues=["ring", "two-cups"])
        before = await brain.recall_memory("story", cues=["ring"])
        assert [row["event_id"] for row in before["working"]] == ["reply-8", "cafe"]
        assert before["working"][0]["repetitions"] == 9
        assert before["attention"]["mode"] == "verify"
        await brain.run_sleep_consolidation("story")
        assert (await brain.recall_memory("story", cues=["ring"]))["working"] == before["working"]
        for i in range(8):
            await see(brain, "story", f"rumour-{i}", cues=["ring"], source="reported",
                      facts=[{**HERE, "value": f"elsewhere-{i}"}])
        tick = await brain.heartbeat_tick("story", memory_cues=["ring"])
        assert len(tick["memory"]["working"]) == 7
        assert any(r["event_id"] == "street" for r in tick["memory"]["working"])
        assert (await brain.recall_memory("story", probe=[HERE]))["probe"]["status"] == "verified"
        assert (await brain.recall_memory("story", probe=[DRAFT]))["probe"]["status"] == "unknown"


async def test_fatigue_reduces_indirect_activation_without_changing_verified_knowledge(tmp_path: Path) -> None:
    async with session(tmp_path / "energy.db", FixedClock(NOW - timedelta(hours=9))) as brain:
        for scope, budget in (("rested", 1.0), ("tired", 0.02)):
            for index in range(5):
                await see(brain, scope, f"visit-{index}", cues=["steps", "lamp"] if index == 0 else ["lamp"],
                          facts=[CALL], episode=f"episode-{index}")
            state = await brain.homeostasis.load_state(scope)
            state.energy.v_cognitive = budget
            await brain.homeostasis.save_state(scope, state)
            tick = await brain.heartbeat_tick(scope, memory_cues=["steps"], affect_scope="soul")
            assert tick["memory"]["working"][0]["event_id"] == "visit-0"
            assert any(r["reason"] == "linked" for r in tick["memory"]["working"]) == (scope == "rested")
            assert (await brain.recall_memory(scope, probe=[CALL], episode_id="episode-4"))["probe"]["status"] == "verified"
