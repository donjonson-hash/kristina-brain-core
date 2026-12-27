"""A preference can soften caution, but cannot create an intention or certify itself."""
import asyncio
from dataclasses import asdict, replace

import pytest
from test_memory_habit import HABIT
from test_memory_pause import session, withdraw
from test_memory_priority import SCOPE, event, feedback, rest, seed

from kristina_brain import PersonaProfile

PREFERENCE = replace(HABIT, memory_preference=True)


def test_preference_requires_habit_and_explicit_opt_in():
    assert not HABIT.memory_preference
    for value in (True, "true", 1):
        with pytest.raises(ValueError, match="memory_preference"):
            replace(HABIT, memory_habit=False, memory_preference=value)
    assert PersonaProfile.from_dict(asdict(PREFERENCE)).memory_preference


async def prepare(brain):
    assert (await seed(brain, 0.96, 0.24))["selected"] == "privateE"
    await rest(brain)
    await feedback(brain, -0.12, -0.02)
    first = await rest(brain)
    assert first["selected"] == "privateE"
    brain.clock.advance(minutes=1)
    await event(brain, "closedE", "Мы закрыли вечернее чтение.", -0.11)
    await event(brain, "closedM", "Мы закрыли утреннее чтение.", -0.02)


async def test_two_costs_survive_restart_but_assisted_selection_cannot_vote_for_itself(tmp_path):
    async with session(tmp_path, profile=PREFERENCE) as brain:
        await prepare(brain)
        clock = brain.clock
    async with session(tmp_path, clock, PREFERENCE) as a, session(tmp_path, clock, PREFERENCE) as b:
        clock.advance(hours=1)
        ticks = await asyncio.gather(a.heartbeat_tick(SCOPE), b.heartbeat_tick(SCOPE))
        p, other = (tick["memory"]["priority"] for tick in ticks)
        assert p == other and p["selected"] == "privateE"
        report = p["preference"]
        assert report["unassisted"] == report["adverse"] == 2
        assert report["without_preference"]["selected"] is None
        assert "unassisted" not in p["criteria"]["last_outcome"]["choice"]
        state = await a.store.get_expectation_state(SCOPE)
        assert len(state["private_preferences"]) == 2
        assert not state["private_comparison"]["unassisted"]
        await b.preview_proactive(SCOPE, variants=[{"name": "later", "hours_ahead": 12}])
        clock.advance(hours=48)
        assert await rest(a) == p
        assert await b.store.get_expectation_state(SCOPE) == state
        clock.advance(minutes=1)
        await event(a, "newE", "Мы вернули вечернее чтение.", -0.2)
        await event(a, "newM", "Мы вернули утреннее чтение.", 0.1)
        later = await rest(b)
        assert later["preference"]["unassisted"] == 2
        assert later["preference"]["adverse"] == 3
        assert later["preference"]["relief"] < report["relief"]
        assert later["selected"] is None
        assert not await a.intentions.list_for_scope(SCOPE)


@pytest.mark.parametrize(("sid", "eligible", "votes"), [("closedE", 2, 1), ("closedM", 1, 0)])
async def test_loss_of_support_removes_its_influence_and_reset_removes_the_history(tmp_path, sid, eligible, votes):
    async with session(tmp_path, profile=PREFERENCE) as brain:
        await prepare(brain)
        assert (await rest(brain))["preference"]["relief"] > 0
        await withdraw(brain, sid)
        p = await rest(brain)
        assert len(p["scores"]) == eligible
        assert p["preference"]["relief"] == 0 and p["preference"]["unassisted"] == votes
        assert p["selected"] == p["preference"]["without_preference"]["selected"]
        assert len((await brain.store.get_expectation_state(SCOPE))["private_preferences"]) == 1
        await brain.clear_expectations(SCOPE)
        assert "private_preferences" not in (await brain.store.get_expectation_state(SCOPE) or {})
        assert "privateE" not in str(await rest(brain))


async def test_cross_author_contest_cannot_build_a_preference(tmp_path, monkeypatch):
    async with session(tmp_path, profile=PREFERENCE) as brain:
        register = brain.record_memory_source

        async def mixed(scope, *, source):
            if source.source_id.startswith("privateM") or source.source_id.endswith("M"):
                source = source.model_copy(update={"author_id": "other"})
            return await register(scope, source=source)

        monkeypatch.setattr(brain, "record_memory_source", mixed)
        await prepare(brain)
        p = await rest(brain)
        assert p["criteria"]["unfavorable"] == 2
        assert p["preference"]["unassisted"] == 0 and p["selected"] is None


async def test_no_retroactive_votes_from_legacy_comparisons(tmp_path):
    async with session(tmp_path, profile=HABIT) as brain:
        await prepare(brain)
        clock = brain.clock
    async with session(tmp_path, clock, PREFERENCE) as engine:
        p = await rest(engine)
        assert p["criteria"]["unfavorable"] == 2 and p["selected"] is None
        assert p["preference"]["unassisted"] == 0
        assert "private_preferences" not in (await engine.store.get_expectation_state(SCOPE))


async def test_reset_during_preference_read_discards_stale_result(tmp_path, monkeypatch):
    async with session(tmp_path, profile=PREFERENCE) as brain:
        await prepare(brain)
        lookup = brain.store.find_memory_entries
        reset = False

        async def interrupt(*args, **kwargs):
            nonlocal reset
            rows = await lookup(*args, **kwargs)
            if not reset and {"freshE", "freshM", "closedE", "closedM"} <= set(kwargs.get("source_ids", ())):
                reset = True
                await brain.clear_expectations(SCOPE)
            return rows

        monkeypatch.setattr(brain.store, "find_memory_entries", interrupt)
        report = await rest(brain)
        assert reset and "privateE" not in str(report)
        assert "private_preferences" not in (await brain.store.get_expectation_state(SCOPE) or {})
