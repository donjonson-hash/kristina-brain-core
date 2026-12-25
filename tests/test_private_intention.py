"""Private commitment is a distinct transition, never an executable command."""
import json
import sqlite3
from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


def clock_at_start():
    return FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))


async def set_mood(core, energy=0.65, anxiety=0.25, curiosity=0.68):
    value = await core._db.load_fast_state(core._scope)
    value["state"].update(energy=energy, anxiety=anxiety, curiosity=curiosity)
    await core._db.save_fast_state_atomic(core._scope, value)


async def observe(core, uid, reaction="neutral", cue="weather", **extra):
    await core.process(dict(type="lab_observation", id=uid, text="Наблюдение номер " + uid,
                            cues=[cue], reaction=reaction, intensity=0 if reaction == "neutral" else 0.8, **extra))


async def step(core, uid):
    return await core.process(dict(type="tick", id=uid))


async def make_wish(core, clock):
    await observe(core, "cloud", "curiosity", expectation="lab.rain")
    clock.advance(hours=1)
    await set_mood(core)
    row = await step(core, "recall")
    assert row["impulse"]["status"] == "wish"
    assert row["private_intention"]["reason"] == "fresh_wish"
    assert not await core._db.private_intentions()
    clock.advance(minutes=1)
    return row["impulse"]


@pytest.mark.parametrize(("scales", "expected"), [
    ({}, "intend"), ({"energy": 0.3}, "wish"), ({"anxiety": 0.9}, "decline"),
])
async def test_one_wish_three_outcomes_and_no_execution(tmp_path, scales, expected):
    path, clock = tmp_path / "lab.db", clock_at_start()
    async with AutonomousCore(path, clock=clock) as core:
        first = await make_wish(core, clock)
        await set_mood(core, **scales)
        before = await core.status()
        row = await step(core, "decide")
        d = row["private_intention"]
        assert not row["sent"] and not row["working"] and d["status"] == expected
        assert d["wish_at"] == first["evaluated_at"] < d["decided_at"]
        assert row["impulse"] == dict(first, changed=False) and d["evaluations"] == 1
        assert d["plan"] == (dict(kind="check_outcome", when="linked_observation",
                                  expectation_id="lab.rain", source_id="mock.cloud") if expected == "intend" else None)
        assert (await step(core, "decide"))["duplicate"]
        assert "Наблюдение номер" not in json.dumps(d, ensure_ascii=False)
    clock.advance(minutes=1)
    async with AutonomousCore(path, clock=clock) as core:
        assert (await step(core, "again"))["private_intention"] == dict(d, changed=False)
        current = await core.status()
        assert current["sources"] == before["sources"] and current["beliefs"] == before["beliefs"]
        assert not current["awaiting"] and not await core._db._run(
            lambda db: db.execute("SELECT 1 FROM brain_durable_intentions").fetchone())
        assert len((await core._db.get_expectation_state(core._scope))["pending"]) == 1


@pytest.mark.parametrize(("cue", "reaction", "expected"), [
    ("weather", "warmth", "intend"), ("weather", "frustration", "decline"), ("concert", "warmth", "wish"),
])
async def test_verified_experience_changes_a_choice_at_equal_readiness(tmp_path, cue, reaction, expected):
    clock = clock_at_start()
    async with AutonomousCore(tmp_path / "lab.db", clock=clock) as core:
        await observe(core, "old", cue=cue, expectation="lab.old")
        await observe(core, "result", reaction, cue="outcome", resolves="lab.old")
        await make_wish(core, clock)
        await set_mood(core, energy=0.3)
        decision = (await step(core, "decision"))["private_intention"]
        assert decision["status"] == expected and decision["without_experience"] == "wish"
        assert [e["source_id"] for e in decision["evidence"]] == (["mock.result"] if cue == "weather" else [])


async def test_no_promotion_of_a_held_impulse_and_no_early_retry(tmp_path):
    clock = clock_at_start()
    async with AutonomousCore(tmp_path / "hold.db", clock=clock) as core:
        await observe(core, "cloud", "curiosity", expectation="lab.rain")
        clock.advance(hours=1)
        await set_mood(core, energy=0.25, anxiety=0.8)
        row = await step(core, "held")
        assert row["impulse"]["status"] == "hold" and row["private_intention"]["status"] == "idle"
        clock.advance(minutes=16)
        await set_mood(core)
        assert (await step(core, "fresh"))["private_intention"]["reason"] == "fresh_wish"
        clock.advance(minutes=1)
        await set_mood(core, energy=0.3)
        assert (await step(core, "consider"))["private_intention"]["status"] == "wish"
        clock.advance(minutes=2)
        await set_mood(core, energy=0.9)
        assert not (await step(core, "short"))["private_intention"]["changed"]
        clock.advance(minutes=14)
        decided = (await step(core, "later"))["private_intention"]
        assert decided["status"] == "intend" and decided["evaluations"] == 2


async def test_matching_resolution_retires_only_its_plan_even_at_night(tmp_path):
    clock = clock_at_start()
    async with AutonomousCore(tmp_path / "rain.db", clock=clock) as core:
        await make_wish(core, clock)
        assert (await step(core, "decide"))["private_intention"]["plan"]
        await observe(core, "bus", cue="traffic", expectation="lab.bus")
        await observe(core, "arrival", cue="traffic", resolves="lab.bus")
        row = await step(core, "unrelated")
        assert row["private_intention"]["plan"]["expectation_id"] == "lab.rain"
        await observe(core, "rain", resolves="lab.rain")
        clock.advance(hours=13)
        row = await step(core, "night")
        assert row["night"] and row["private_intention"]["reason"] == "resolved"
        assert not row["private_intention"]["plan"] and not await core._db.private_intentions()
        assert not row["sent"]


async def test_failure_rolls_back_plan_and_recovery_preserves_its_origin(tmp_path, monkeypatch):
    clock = clock_at_start()
    async with AutonomousCore(tmp_path / "world.db", clock=clock) as core:
        await make_wish(core, clock)
        loop = Scheduler(core)
        await loop.begin(60, "UTC")

        async def fail(*args):
            raise sqlite3.OperationalError("failed log")

        with monkeypatch.context() as patch:
            patch.setattr(core._db, "log_tick", fail)
            with pytest.raises(sqlite3.OperationalError):
                await loop.step()
        assert not await core._db.private_intentions()
        d = (await loop.step())["private_intention"]
        assert d["decided_seq"] == 1 and d["evaluations"] == 1
        panel = render(await loop.view())
        assert "От желания к намерению" in panel and "check_outcome" not in panel
        await loop.finish()


async def test_missing_source_cancels_plan_without_hallucinating_an_outcome(tmp_path):
    clock = clock_at_start()
    async with AutonomousCore(tmp_path / "missing.db", clock=clock) as core:
        await make_wish(core, clock)
        assert (await step(core, "decide"))["private_intention"]["plan"]
        async with core._db.turn():
            await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources"))
        row = await step(core, "lost")
        assert row["private_intention"]["reason"] == "unavailable"
        assert not await core._db.private_intentions()
        assert not (await core.status())["beliefs"]


async def test_new_related_experience_can_reverse_the_existing_plan(tmp_path):
    clock = clock_at_start()
    async with AutonomousCore(tmp_path / "new-evidence.db", clock=clock) as core:
        await make_wish(core, clock)
        assert (await step(core, "first"))["private_intention"]["status"] == "intend"
        await observe(core, "another", expectation="lab.another")
        await observe(core, "confirmation", "frustration", cue="outcome", resolves="lab.another")
        clock.advance(hours=1)
        await step(core, "attention")
        clock.advance(minutes=1)
        await set_mood(core)
        review = (await step(core, "review"))["private_intention"]
        assert review["evaluations"] == 2
        assert review["previous"] == "intend" and review["continuity"] > 0
        assert review["status"] == "decline" and review["plan"] is None
        assert review["without_experience"] == "intend"
        assert (await step(core, "quiet"))["private_intention"]["evaluations"] == 2
