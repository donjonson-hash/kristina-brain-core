"""Neutral probes should follow verified experience, not labels, order or global mood."""

from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))


def sighting(uid, *objects):
    return dict(type="lab_observation", id=uid, text="Предметы на столе.", objects=list(objects))


def result(uid, parent, reaction):
    return dict(type="lab_observation", id=uid, text="Последствие встречи.", consequence_of=parent,
                reaction=reaction, intensity=0.0 if reaction == "neutral" else 0.8)


async def episode(core, uid, object_id, reaction):
    await core.process(sighting(uid, object_id))
    await core.process(result(uid + "-result", uid, reaction))


async def probe(core, clock, *objects):
    await core.process(sighting("probe", *objects))
    clock.advance(hours=1)
    tick = await core.process(dict(type="tick", id="choice"))
    assert not tick["sent"]
    assert not (await core._db.get_expectation_state(core._scope) or {}).get("pending")
    assert not await core._db.private_intentions()
    return tick


async def test_reversing_history_alone_reverses_attention(tmp_path):
    moods = []
    for preferred, other in [("letter", "box"), ("box", "letter")]:
        clock = start()
        async with AutonomousCore(tmp_path / f"{preferred}.db", clock=clock) as core:
            await episode(core, "first", preferred, "warmth")
            await episode(core, "second", other, "frustration")
            tick = await probe(core, clock, "letter", "box")
            moods.append(tick["emotions"])
            choice = tick["significance"]
            assert choice["status"] == "attend" and choice["selected"] == preferred
            options = {c["object_id"]: c for c in choice["candidates"]}
            assert options[preferred]["positive"] == options[other]["negative"] == 1
            assert options[preferred]["score"] > options[other]["score"]
    assert moods[0] == moods[1]


@pytest.mark.parametrize("objects,reaction", [(("box", "letter"), "warmth"), (("letter",), "frustration")])
async def test_no_forced_winner_for_a_tie_or_a_single_negative_option(tmp_path, objects, reaction):
    clock = start()
    async with AutonomousCore(tmp_path / "abstain.db", clock=clock) as core:
        for obj in objects:
            await episode(core, "old-" + obj, obj, reaction)
        choice = (await probe(core, clock, *objects))["significance"]
        assert choice["status"] == "abstain" and not choice.get("selected")


async def test_first_three_letters_do_not_force_interest_in_fourth(tmp_path):
    path, clock = tmp_path / "letters.db", start()
    async with AutonomousCore(path, clock=clock) as core:
        for uid, reaction in [("one", "warmth"), ("two", "frustration"), ("three", "neutral")]:
            await episode(core, uid, "letter", reaction)
        assert (await core.process(result("one-result", "one", "warmth")))["duplicate"]
    async with AutonomousCore(path, clock=clock) as core:
        choice = (await probe(core, clock, "letter"))["significance"]
        candidate, = choice["candidates"]
        assert candidate["positive"] == candidate["negative"] == candidate["neutral"] == 1
        assert choice["status"] == "abstain" and not choice.get("selected")


async def test_restart_does_not_repeat_attention_or_count_the_probe_as_experience(tmp_path):
    path, clock = tmp_path / "once.db", start()
    async with AutonomousCore(path, clock=clock) as core:
        await episode(core, "first", "letter", "warmth")
        choice = (await probe(core, clock, "letter"))["significance"]
        assert choice["status"] == "attend" and choice["changed"]
    async with AutonomousCore(path, clock=clock) as core:
        assert (await core.process(sighting("probe", "letter")))["duplicate"]
        clock.advance(minutes=1)
        again = await core.process(dict(type="tick", id="again"))
        assert not again["significance"]["changed"]
        assert not again["sent"]
        await core.process(sighting("later", "letter"))
        clock.advance(hours=1)
        later = await core.process(dict(type="tick", id="later-tick"))
        candidate, = later["significance"]["candidates"]
        assert (candidate["positive"], candidate["negative"], candidate["neutral"]) == (1, 0, 0)


async def test_missing_negative_original_cannot_leave_an_apparent_positive_winner(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "lost.db", clock=clock) as core:
        await episode(core, "first", "letter", "warmth")
        await episode(core, "second", "letter", "frustration")
        async with core._db.turn():
            await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id='mock.second-result'"))
        choice = (await probe(core, clock, "letter"))["significance"]
        assert choice["status"] == "partial" and not choice.get("selected")


async def test_no_injected_preference_or_false_assignment_of_credit(tmp_path):
    async with AutonomousCore(tmp_path / "links.db", clock=start()) as core:
        await core.process(sighting("pair", "letter", "box"))
        await episode(core, "first", "letter", "warmth")
        before = await core.status()
        for invalid in [
            sighting("duplicate", "letter", "letter"),
            {**sighting("loaded", "box"), "reaction": "curiosity", "intensity": 0.7},
            {**sighting("prompted", "letter"), "expectation": "lab.open"},
            result("missing", "absent", "warmth"),
            result("ambiguous", "pair", "warmth"),
            result("double", "first", "frustration"),
            result("chain", "first-result", "warmth"),
        ]:
            with pytest.raises(ValueError):
                await core.process(invalid)
        assert await core.status() == before


async def test_curiosity_can_explore_without_inventing_evidence(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "novel.db", clock=clock) as core:
        await core.process(sighting("first", "unknown"))
        clock.advance(hours=1)
        state = await core._db.load_fast_state(core._scope)
        state["state"].update(curiosity=0.98, energy=0.95, anxiety=0.05)
        await core._db.save_fast_state_atomic(core._scope, state)
        row = await core.process(dict(type="tick", id="explore"))
        view = row["significance"]
        assert view["status"] == "explore" and view["selected"] == "unknown"
        assert not view["candidates"][0]["evidence"] and row["working"] == 1
        assert row["impulse"]["status"] == "idle" and not row["sent"]


async def test_sleep_and_failed_heartbeat_leave_neutral_scene_available(tmp_path, monkeypatch):
    import sqlite3

    from kristina_brain.autonomous.live import Scheduler

    clock = start()
    async with AutonomousCore(tmp_path / "rollback.db", clock=clock) as core:
        await episode(core, "old", "letter", "warmth")
        await core.process(sighting("probe", "letter"))
        clock.advance(hours=15)
        night = await core.process(dict(type="tick", id="night"))
        assert night["significance"]["reason"] == "night"
        clock.advance(hours=9)
        loop = Scheduler(core)
        await loop.begin(60, "UTC")

        async def fail(*args):
            raise sqlite3.OperationalError("write failed")

        with monkeypatch.context() as patch:
            patch.setattr(core._db, "log_tick", fail)
            with pytest.raises(sqlite3.OperationalError):
                await loop.step()
        assert (await core._db.object_scene("probe"))["decision"] is None
        choice = (await loop.step())["significance"]
        assert choice["selected"] == "letter" and choice["changed"]
        await loop.finish()
