"""Independent returns are revisable evidence, never a new decision or obligation."""
import asyncio
from dataclasses import asdict, replace

import pytest
from test_memory_pause import session, withdraw
from test_memory_preference import PREFERENCE
from test_memory_priority import SCOPE, event, rest, seed

from kristina_brain import PersonaProfile
from kristina_brain.memory_values import values_report

VALUES = replace(PREFERENCE, memory_values=True)
SEQUENCE = (("перенесли", 0.29, 1), ("закрыли", 1, 0.01), ("получили", -0.31, 1),
            ("вернули", 1, -0.65), ("нашли", -0.97, 1), ("потеряли", 1, 1))


def test_values_require_an_explicit_preference_chain():
    assert not PREFERENCE.memory_values
    for bad in (True, 1, "true"):
        with pytest.raises(ValueError, match="memory_values"):
            replace(PREFERENCE, memory_preference=False, memory_values=bad)
    assert PersonaProfile.from_dict(asdict(VALUES)).memory_values


async def step(brain, index):
    verb, evening, morning = SEQUENCE[index]
    brain.clock.advance(minutes=1)
    await event(brain, f"e{index}", f"Мы {verb} вечернее чтение.", evening)
    await event(brain, f"m{index}", f"Мы {verb} утреннее чтение.", morning)


async def start(brain, count):
    await seed(brain, 0.99, 0.69)
    await rest(brain)
    for index in range(count):
        await step(brain, index)
        await rest(brain)


async def test_returns_require_later_evidence_and_survive_restart_without_extra_votes(tmp_path):
    async with session(tmp_path, profile=VALUES) as brain:
        await start(brain, 2)
        assert (await rest(brain))["values"]["status"] == "undetermined"
        await step(brain, 2)
        clock = brain.clock
    async with session(tmp_path, clock, VALUES) as a, session(tmp_path, clock, VALUES) as b:
        clock.advance(hours=1)
        ticks = await asyncio.gather(a.heartbeat_tick(SCOPE), b.heartbeat_tick(SCOPE))
        p, other = (t["memory"]["priority"] for t in ticks)
        assert p == other and p["selected"] == "privateM"
        topic = p["values"]["topics"]["privateE"]
        assert topic["status"] == "provisional" and len(topic["returns"]) == 1
        assert "value_basis" not in str(p["criteria"])
        state = await a.store.get_expectation_state(SCOPE)
        await b.preview_proactive(SCOPE, variants=[{"name": "later", "hours_ahead": 12}])
        clock.advance(hours=48)
        assert await rest(b) == p and await a.store.get_expectation_state(SCOPE) == state
        assert not await a.intentions.list_for_scope(SCOPE)


async def test_withdrawing_a_late_source_preserves_only_earlier_supported_returns(tmp_path):
    async with session(tmp_path, profile=VALUES) as brain:
        await start(brain, 6)
        before = (await rest(brain))["values"]["topics"]
        assert before["privateE"]["needed"] == before["privateM"]["needed"] == 2
        await withdraw(brain, "e4")
        after = (await rest(brain))["values"]["topics"]
        for key in ("privateE", "privateM"):
            assert after[key]["status"] == "provisional"
            assert after[key]["returns"] == before[key]["returns"][:1]
        await withdraw(brain, "m0")
        assert not (await rest(brain))["values"]["topics"]
        await brain.clear_expectations(SCOPE)
        assert "private_preferences" not in (await brain.store.get_expectation_state(SCOPE) or {})


@pytest.mark.parametrize("gap", ["assisted", "missing", "legacy", "duplicate"])
async def test_no_invented_return_across_an_ineligible_or_missing_choice(tmp_path, gap):
    async with session(tmp_path, profile=VALUES) as brain:
        await start(brain, 4)
        state = await brain.store.get_expectation_state(SCOPE)
        current = {w["source_id"]: w["decisions"][-1] for w in state["private_desires"]}
        history = state["private_preferences"]
        assert len((await values_report(brain.store, SCOPE, current, history))["topics"]) == 2
        if gap == "assisted":
            history[1]["choice"]["unassisted"] = False
        elif gap == "legacy":
            history[1]["choice"].pop("value_basis")
        elif gap == "missing":
            # Dropping the middle link would otherwise splice two separate runs.
            history[2]["choice"]["at"] = history[1]["choice"]["at"]
        else:
            history[2]["choice"]["revision"] = history[1]["choice"]["revision"]
        assert not (await values_report(brain.store, SCOPE, current, history))["topics"]


async def test_comparisons_from_two_authors_never_become_a_value(tmp_path, monkeypatch):
    async with session(tmp_path, profile=VALUES) as brain:
        register = brain.record_memory_source

        async def mixed(scope, *, source):
            if source.source_id.startswith(("privateM", "m")):
                source = source.model_copy(update={"author_id": "other"})
            return await register(scope, source=source)

        monkeypatch.setattr(brain, "record_memory_source", mixed)
        await start(brain, 4)
        assert not (await rest(brain))["values"]["topics"]


async def test_reset_racing_the_ownership_check_cannot_leak_an_old_return(tmp_path, monkeypatch):
    async with session(tmp_path, profile=VALUES) as brain:
        await start(brain, 2)
        await step(brain, 2)
        lookup = brain.store.find_memory_entries
        reset = False

        async def interrupt(*args, **kwargs):
            nonlocal reset
            rows = await lookup(*args, **kwargs)
            if not reset and {"e0", "e1", "e2", "m0", "m1", "m2"} <= set(kwargs.get("source_ids", ())):
                reset = True
                await brain.clear_expectations(SCOPE)
            return rows

        monkeypatch.setattr(brain.store, "find_memory_entries", interrupt)
        result = await rest(brain)
        assert reset and "privateE" not in str(result)
        assert "private_preferences" not in (await brain.store.get_expectation_state(SCOPE) or {})
