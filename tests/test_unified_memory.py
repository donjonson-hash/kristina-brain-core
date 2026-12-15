"""Memory retrieval across time, observer boundaries, learning, sleep and correction."""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from kristina_brain import BrainEngine, FixedClock
from kristina_brain.expectations import ExpectationConflict
from kristina_brain.postgres_store import create_state_store

HERE = {"subject": "party", "relation": "place", "value": "town"}
AWAY = {**HERE, "value": "home"}
GUEST = {"subject": "party", "relation": "guest", "value": "visitor-a"}


@asynccontextmanager
async def session(db: str | Path) -> AsyncIterator[BrainEngine]:
    brain = BrainEngine(create_state_store(db), clock=FixedClock(datetime(2026, 1, 1, 12, tzinfo=UTC)))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def event(brain: BrainEngine, scope: str, name: str) -> str:
    update = await brain.ingest_message(
        scope_id=scope, user_input="Unstructured private observation", event_id=name, affect_scope="soul",
    )
    assert update["event_applied"]
    return name


async def answer(brain: BrainEngine, scope: str, name: str) -> str:
    result = await brain.record_assistant_reply(
        scope_id=scope, reply_id=name, reply_text="Private dream imagery", is_proactive=True,
    )
    assert result["accepted"]
    return name


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_one_hop_after_sleep_does_not_mix_visits_or_people(tmp_path: Path, backend: str) -> None:
    if backend == "postgres" and not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    db = tmp_path / "night.db" if backend == "sqlite" else os.environ["TEST_DATABASE_URL"]
    scope = f"npc:{uuid4().hex}"
    async with session(db) as brain:
        for name, facts, cues in (
            ("first", [AWAY], ["rain", "road"]),
            ("second", [GUEST], ["two-cups", "rain"]),
        ):
            await brain.observe_scene(
                scope, event_id=await event(brain, scope, name), source="observed",
                facts=facts, episode_id=name, cues=cues,
            )
        await brain.observe_scene(
            scope, event_id=await event(brain, scope, "now"), source="confirmed", facts=[HERE]
        )
        await event(brain, scope + ":other", "now")
        for i in range(3):
            reply = await answer(brain, scope, f"dream-{i}")
            await brain.record_dream(scope, reply_id=reply, facts=[AWAY, GUEST], cues=["ring", "two-cups"])
        await brain.run_sleep_consolidation(scope, affect_scope="soul")
        assert not (await brain.record_dream(
            scope, reply_id=reply, facts=[GUEST, AWAY], cues=["two-cups", "ring"]
        ))["applied"]
        for i in range(35):
            await event(brain, scope, f"weather-{i}")

    async with session(db) as brain:
        before = await brain.store.get_expectation_state(scope)
        result = await brain.recall_memory(scope, cues=["ring"])
        assert [r["event_id"] for r in result["working"]] == ["dream-2", "second"]
        motif, linked = result["working"]
        assert motif["source"] == "dream" and motif["repetitions"] == 3
        assert linked["via"] == ["two-cups"] and linked["zone"] == "episode"
        assert "Private" not in str(result)
        # Facts in different episodes cannot jointly prove the conjunction.
        for when in ("first", "second", "third"):
            view = await brain.recall_memory(scope, probe=[GUEST, AWAY], episode_id=when)
            assert view["probe"]["status"] == "unknown"
        current = await brain.recall_memory(scope, cues=["ring"], probe=[AWAY], limit=1)
        assert current["probe"]["status"] == "contradicted" and current["working"][0]["event_id"] == "now"
        assert not (await brain.recall_memory(scope + ":other"))["working"]
        assert not (await brain.recall_memory("soul"))["working"]
        assert before == await brain.store.get_expectation_state(scope)
        with pytest.raises(ValueError, match="one encounter"):
            await brain.recall_memory(scope, probe=[AWAY, {**GUEST, "subject": "other"}])
        with pytest.raises(ValueError, match="alias"):
            await brain.recall_memory(scope, probe=[{**GUEST, "relation": "alias"}])


async def test_two_writers_can_retry_a_dream_but_cannot_restore_a_reset(tmp_path: Path) -> None:
    db, scope = tmp_path / "race.db", "observer"
    async with session(db) as a, session(db) as b:
        reply = await answer(a, scope, "first")
        results = await asyncio.gather(*(engine.record_dream(scope, reply_id=reply, facts=[GUEST]) for engine in (a, b)))
        assert sum(r["applied"] for r in results) == 1
        with pytest.raises(ExpectationConflict):
            await b.record_dream(scope, reply_id=reply, facts=[AWAY])
        with pytest.raises(ValueError):
            await b.record_dream(scope, reply_id=reply, facts=[{**AWAY, "replaces": "fake"}])
        assert (await a.clear_expectations(scope))["applied"]
        with pytest.raises(ExpectationConflict):
            await b.record_dream(scope, reply_id=reply, facts=[GUEST])
        assert (await b.recall_memory(scope))["working"] == []
        # Even a clear that happened before the first write needs a revision barrier.
        reply = await answer(a, scope, "late")
        await a.clear_expectations(scope)
        with pytest.raises(ExpectationConflict):
            await b.record_dream(scope, reply_id=reply, facts=[AWAY])


async def test_past_corrected_as_one_unit_never_authorizes_a_present_action(tmp_path: Path) -> None:
    async with session(tmp_path / "steps.db") as brain:
        scope = "guide"
        key = "requested"
        start = await event(brain, scope, "first")
        await brain.observe_scene(scope, event_id=start, source="observed", episode_id="order", facts=[HERE])
        await brain.open_expectation(scope, expectation_id="item", key=key, source_event_id=start)
        assert (await brain.recall_memory(scope, cues=[key]))["working"][0]["zone"] == "expectation"
        outcome = await event(brain, scope, "asked")
        await brain.resolve_expectation(scope, expectation_id="item", outcome_event_id=outcome, outcome="occurred")
        # Same opaque ID in an unrelated reply must not turn it into a causal link.
        await brain.record_dream(scope, reply_id=await answer(brain, scope, start), facts=[GUEST])
        retrieved = (await brain.recall_memory(scope, cues=[key]))["working"]
        assert [(r["zone"], r["reason"]) for r in retrieved] == [("outcome", "direct"), ("episode", "cause")]
        visit = await event(brain, scope, "visit")
        record: dict[str, Any] = dict(event_id=visit, source="observed", episode_id="last-year",
                                      facts=[AWAY, GUEST], cues=["map"])
        assert (await brain.observe_scene(scope, **record))["applied"]
        assert not (await brain.observe_scene(scope, **record))["applied"]
        for change in ({"cues": ["other"]}, {"episode_id": None}):
            with pytest.raises(ExpectationConflict):
                await brain.observe_scene(scope, **{**record, **change})
        opportunity = [{"metric": "delivered", "keys": [key], "level": 0, "value": 2, "deadline": 30,
                        "actions": [{"name": "deliver", "cost": 1, "limit": 1, "requires": [GUEST]}]}]
        decision = await brain.consider_goals(scope, event_id=visit, tick=2, opportunities=opportunity)
        assert decision["status"] == "waiting"
        assert (await brain.scene_memory(scope))["facts"] == []
        assert (await brain.recall_memory(scope, probe=[GUEST]))["probe"]["status"] == "unknown"

        correct = await event(brain, scope, "correction")
        change_guest = {**GUEST, "value": "visitor-b", "replaces": visit}
        patch = {**record, "source": "confirmed", "event_id": correct}
        with pytest.raises(ExpectationConflict):
            await brain.observe_scene(scope, **{**patch, "facts": [change_guest, {**HERE, "replaces": "invalid"}]})
        old = await brain.recall_memory(scope, probe=[GUEST], episode_id="last-year")
        assert old["probe"]["status"] == "verified"
        await brain.observe_scene(scope, **{**patch, "facts": [change_guest]})
        corrected = await brain.recall_memory(scope, probe=[GUEST], episode_id="last-year")
        assert corrected["probe"]["status"] == "contradicted"
        assert corrected["probe"]["slots"][0]["evidence"]["value"] == "visitor-b"
        # An unrelated dream still carries the previous image, with its own source.
        assert [r["source"] for r in corrected["working"] if "visitor-a" in str(r["facts"])] == ["dream"]
        assert (await brain.recall_memory(scope, probe=[AWAY], episode_id="last-year"))["probe"]["status"] == "verified"
        now = await event(brain, scope, "arrived")
        await brain.observe_scene(scope, event_id=now, source="confirmed", facts=[GUEST, HERE])
        plan = await brain.consider_goals(scope, event_id=now, tick=3, opportunities=opportunity)
        assert plan["active"]["scene_evidence"] == [now]
        claimed = await brain.claim_goal(
            scope, event_id=await event(brain, scope, "ready"), tick=4,
            goal_id=plan["active"]["goal_id"], opportunities=opportunity,
        )
        working = (await brain.recall_memory(scope, cues=["delivered"]))["working"]
        assert {r["zone"] for r in working} == {"outcome", "goal"}
        assert all("command" not in r for r in working)
        assert claimed["command"]["command_id"] not in str(working)
        await brain.clear_expectations(scope)
        assert not (await brain.recall_memory(scope, episode_id="last-year"))["working"]


async def test_legacy_records_and_repetitions_survive_compaction_without_fabricating_evidence(tmp_path: Path) -> None:
    async with session(tmp_path / "legacy.db") as brain:
        scope = "guide"
        # Pre-1.17 outcomes have no outcome_revision and 1.16 leads have no cue index.
        raw = {
            "scene": {"facts": [], "leads": [{**HERE, "source": "reported", "event_id": "old", "revision": 1}]},
            "history": [{"key": "demand", "source_event_id": "a", "source_revision": 1,
                         "outcome_event_id": "b", "outcome": "did_not_occur"}],
            "beliefs": {"demand": {"positive": 0, "negative": 1, "probability": 1 / 3}},
        }
        assert await brain.store.commit_expectation_state(scope, raw, expected_rev=0)
        await event(brain, scope, "unrelated")
        assert (await brain.recall_memory(scope, cues=["demand"]))["working"][0]["event_id"] == "b"
        for i in range(3):
            await brain.observe_scene(scope, event_id=await event(brain, scope, f"image-{i}"),
                                      source="dream", facts=[GUEST], cues=["motif"])
        await brain.run_sleep_consolidation(scope)
        motifs = (await brain.recall_memory(scope, cues=["motif"]))["working"]
        assert len(motifs) == 1 and motifs[0]["repetitions"] == 3
        assert (await brain.recall_memory(scope, cues=["town"]))["working"][0]["source"] == "reported"
        assert (await brain.recall_memory(scope, probe=[GUEST]))["probe"]["status"] == "unknown"


async def test_archive_pressure_does_not_overwrite_current_knowledge_or_revive_old_claims(tmp_path: Path) -> None:
    async with session(tmp_path / "full.db") as brain:
        scope = "keeper"
        await brain.observe_scene(scope, event_id=await event(brain, scope, "initial"), source="observed", facts=[HERE])
        for i in range(128):
            await brain.observe_scene(scope, event_id=await event(brain, scope, f"e-{i}"), source="confirmed",
                                      episode_id=f"visit-{i}", facts=[AWAY])
        await brain.observe_scene(scope, event_id=await event(brain, scope, "revisited"), source="confirmed",
                                  episode_id="visit-0", facts=[GUEST])
        await brain.observe_scene(scope, event_id=await event(brain, scope, "latest"), source="observed",
                                  episode_id="visit-128", facts=[GUEST])
        assert (await brain.recall_memory(scope, probe=[HERE]))["probe"]["status"] == "verified"
        assert (await brain.recall_memory(scope, probe=[AWAY, GUEST], episode_id="visit-0"))["probe"]["status"] == "verified"
        assert (await brain.recall_memory(scope, probe=[AWAY], episode_id="visit-1"))["probe"]["status"] == "unknown"
        assert len((await brain.recall_memory(scope))["working"]) == 7
