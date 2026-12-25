"""Contact outcomes must be measured in the local world and influence later attention."""

from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))


def scene(uid, subject):
    return dict(type="lab_observation", id=uid, text="На столе предмет.", objects=[subject])


def contact(uid="answer", source="seen", turns=1):
    return dict(type="lab_observation", id=uid, text="Наблюдение контакта.", consequence_of=source, contact_turns=turns)


async def state(core):
    fast = await core._db.load_fast_state(core._scope)
    reserves = await core._brain.homeostasis.load_state(core._scope)
    return dict(loneliness=fast["state"]["loneliness"], v_cognitive=reserves.energy.v_cognitive)


async def probe(core, clock):
    await core.process(scene("probe", "letter"))
    clock.advance(hours=1)
    tick = await core.process(dict(type="tick", id="look"))
    assert not tick["sent"] and not await core._db.private_intentions()
    return tick["significance"]


async def test_same_contact_has_opposite_effects_and_changes_next_neutral_choice(tmp_path):
    for prior in (0, 3):
        clock = start()
        path = tmp_path / f"prior-{prior}.db"
        async with AutonomousCore(path, clock=clock) as core:
            for i in range(prior):
                await core.process(scene(f"old{i}", f"other{i}"))
                await core.process(contact(f"contact{i}", f"old{i}"))
            await core.process(scene("seen", "letter"))
            measured = (await core.process(contact()))["valuation"]
            assert measured["status"] == "measured" and measured["object_id"] == "letter"
            assert measured["before"]["loneliness"] > measured["after"]["loneliness"]
            assert measured["before"]["v_cognitive"] > measured["after"]["v_cognitive"]
            assert measured["after"] == pytest.approx(await state(core), abs=1e-6)
            assert measured["relief"] > 0 and measured["cost"] > 0
        async with AutonomousCore(path, clock=clock) as core:
            choice = await probe(core, clock)
            candidate, = choice["candidates"]
            if prior:
                assert measured["value"] < 0 and candidate["negative"] == 1
                assert choice["status"] == "abstain" and not choice.get("selected")
            else:
                assert measured["value"] > 0 and candidate["positive"] == 1
                assert choice["status"] == "attend" and choice["selected"] == "letter"


async def test_elapsed_time_and_neutral_ingest_are_not_credited_to_zero_contact(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "quiet.db", clock=clock) as core:
        await core.process(scene("seen", "letter"))
        clock.advance(hours=4)
        zero = (await core.process(contact(turns=0)))["valuation"]
        assert zero["before"] == zero["after"]
        assert zero["value"] == zero["cost"] == zero["relief"] == 0
        candidate, = (await probe(core, clock))["candidates"]
        assert candidate["neutral"] == 1 and candidate["score"] == 0


async def test_same_observable_effect_is_independent_of_text_and_object_label(tmp_path):
    observations = []
    for subject, words in [("letter", "Это восторг!"), ("box", "Это ужасно.")]:
        async with AutonomousCore(tmp_path / f"{subject}.db", clock=start()) as core:
            await core.process(scene("seen", subject))
            result = (await core.process({**contact(), "text": words}))["valuation"]
            observations.append((result["before"], result["after"], result["value"]))
    assert observations[0] == observations[1]


async def test_contact_replay_and_second_outcome_cannot_consume_resources_twice(tmp_path):
    path, clock = tmp_path / "once.db", start()
    async with AutonomousCore(path, clock=clock) as core:
        await core.process(scene("seen", "letter"))
        await core.process(contact())
        before = await state(core)
        totals = await core.status()
    async with AutonomousCore(path, clock=clock) as core:
        assert (await core.process(contact()))["duplicate"]
        with pytest.raises(ValueError):
            await core.process(contact(turns=2))
        with pytest.raises(ValueError):
            await core.process(contact(uid="second"))
        assert await state(core) == before
        assert await core.status() == totals
        candidate, = (await probe(core, clock))["candidates"]
        assert candidate["positive"] == 1


@pytest.mark.parametrize("lost", ["seen", "answer"])
async def test_missing_object_or_contact_source_prevents_credit(tmp_path, lost):
    clock = start()
    async with AutonomousCore(tmp_path / "missing.db", clock=clock) as core:
        await core.process(scene("seen", "letter"))
        await core.process(contact())
        async with core._db.turn():
            await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id=?", ("mock." + lost,)))
        choice = await probe(core, clock)
        assert choice["status"] == "partial" and not choice.get("selected")


async def test_measurement_rejects_injected_evaluations_and_invalid_links(tmp_path):
    async with AutonomousCore(tmp_path / "contract.db", clock=start()) as core:
        await core.process(scene("seen", "letter"))
        before = await state(core)
        totals = await core.status()
        for invalid in [
            {**contact(), "reaction": "neutral", "intensity": 0},
            {**contact(), "reaction": "warmth", "intensity": 0.9},
            {**contact(), "reaction": "neutral"},
            {**contact(), "intensity": 0},
            {**contact(), "value": 1.0},
            {**scene("unlinked", "letter"), "contact_turns": 1},
            contact(source="unknown"),
            *(contact(turns=n) for n in (True, -1, 9, 1.0, "1")),
        ]:
            with pytest.raises(ValueError):
                await core.process(invalid)
        assert await core.status() == totals
        assert await state(core) == before


async def test_equalizing_needs_removes_history_effect(tmp_path):
    baseline = None
    values = []
    for count in (0, 4):
        async with AutonomousCore(tmp_path / f"equal-{count}.db", clock=start()) as core:
            await core.process(scene("prior", "other"))
            await core.process(contact("prior-result", "prior", count))
            await core.process(scene("seen", "letter"))
            if baseline is None:
                baseline = await state(core)
            else:
                assert baseline != await state(core)
                fast = await core._db.load_fast_state(core._scope)
                fast["state"]["loneliness"] = baseline["loneliness"]
                await core._db.save_fast_state_atomic(core._scope, fast)
                hm = await core._brain.homeostasis.load_state(core._scope)
                hm.energy.v_cognitive = baseline["v_cognitive"]
                await core._brain.homeostasis.save_state(core._scope, hm)
            values.append((await core.process(contact()))["valuation"])
    assert values[0] == values[1]


async def test_manual_label_cannot_outvote_measured_contact(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "mixed.db", clock=clock) as core:
        await core.process(scene("seen", "letter"))
        value = (await core.process(contact()))["valuation"]
        await core.process(scene("later", "letter"))
        await core.process(dict(type="lab_observation", id="label", consequence_of="later",
                                text="Ручная оценка", reaction="frustration", intensity=1))
        choice = await probe(core, clock)
        assert choice["selected"] == "letter"
        evidence, = choice["candidates"][0]["evidence"]
        assert evidence["valence"] == value["value"] and evidence["outcome"] == "answer"


async def test_unavailable_reserve_is_not_a_neutral_outcome(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "empty.db", clock=clock) as core:
        await core.process(scene("seen", "letter"))
        hm = await core._brain.homeostasis.load_state(core._scope)
        hm.energy.v_cognitive = 0.12
        await core._brain.homeostasis.save_state(core._scope, hm)
        result = await core.process(contact(turns=8))
        assert result["valuation"]["status"] == "unavailable"
        assert "value" not in result["valuation"]
        assert (await probe(core, clock))["status"] == "partial"


async def test_interrupted_journal_write_rolls_back_contact_and_allows_one_retry(tmp_path, monkeypatch):
    import sqlite3

    async def fail(*args):
        raise sqlite3.OperationalError("failed log")

    clock = start()
    async with AutonomousCore(tmp_path / "rollback.db", clock=clock) as core:
        await core.process(scene("seen", "letter"))
        before = await state(core)
        with monkeypatch.context() as patch:
            patch.setattr(core._db, "save", fail)
            with pytest.raises(sqlite3.OperationalError):
                await core.process(contact())
        assert await state(core) == before
        assert not await core._db.contact_record()
        assert (await core.process(contact()))["valuation"]["status"] == "measured"
        assert (await core.process(contact()))["duplicate"]
        assert (await probe(core, clock))["candidates"][0]["positive"] == 1
