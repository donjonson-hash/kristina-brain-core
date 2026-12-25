"""A repeated change of direction can retire the influence of a former habit."""
import asyncio
from dataclasses import asdict, replace

import pytest
from test_memory_pause import session, withdraw
from test_memory_priority import SCOPE, event, rest, seed
from test_memory_timing import TIMING

from kristina_brain import DEFAULT_PROFILE, PersonaProfile
from kristina_brain.memory_timing import _habit

HABIT = replace(TIMING, memory_habit=True)


def test_habit_is_opt_in_and_requires_the_full_chain():
    assert not TIMING.memory_habit
    for bad in (True, "true", 1):
        with pytest.raises(ValueError, match="memory_habit"):
            replace(DEFAULT_PROFILE, memory_habit=bad)
    assert PersonaProfile.from_dict(asdict(HABIT)).memory_habit


@pytest.mark.parametrize(("sequence", "excluded", "changes"), [
    ("ccncn", 0, 0),     # Two separated exceptions never confirm one another.
    ("ccnnn", 2, 1),     # Subsequent confirmations keep the start of the new history.
    ("ccnncc", 4, 2),    # A reversal is itself reversible.
    ("cncncn", 0, 0),    # Same counts as the previous case, different order.
    ("nnccn", 2, 1),     # One exception cannot revive a superseded baseline.
])
def test_order_matters_even_when_counts_match(sequence, excluded, changes):
    samples = [{"status": "clarified" if x == "c" else "narrowed"} for x in sequence]
    result = _habit(samples)
    assert (result["excluded"], result["changes"]) == (excluded, changes)


async def test_reversal_depends_on_sources_after_restart_and_concurrent_checks(tmp_path):
    async with session(tmp_path, profile=HABIT) as brain:
        await seed(brain, 0.8, 0.8)
        await rest(brain)
        observations = [
            ("Мы перенесли", 0.7, 0.25), ("Мы закрыли", -0.65, -0.2),
            ("Мы вернули", 0.2, -0.65), ("Мы получили", -0.1, 0.9),
            ("Мы потеряли", 0.5, -1), ("Мы нашли", -0.35, 1),
            ("We have not moved", 0.4, -0.88), ("We have not closed", -0.15, 1),
        ]
        clock = brain.clock
        for index, (verb, first, second) in enumerate(observations):
            clock.advance(minutes=1)
            await event(brain, f"e{index}", f"{verb} вечернее чтение.", first)
            await event(brain, f"m{index}", f"{verb} утреннее чтение.", second)
            if index < 7:
                p = await rest(brain)
                assert p["timing"]["habit"]["changes"] == 0
                if index == 5:
                    assert p["timing"]["habit"]["pending"] == "narrowed"

    async with session(tmp_path, clock, HABIT) as a, session(tmp_path, clock, HABIT) as b:
        clock.advance(hours=1)
        ticks = await asyncio.gather(a.heartbeat_tick(SCOPE), b.heartbeat_tick(SCOPE))
        p, other = (tick["memory"]["priority"] for tick in ticks)
        assert other == p and p["selected"] == "privateE"
        review = p["timing"]["habit"]
        assert review["without_habit"]["selected"] is None
        assert review["changes"] == 1 and review["excluded"] == 2
        assert len((await a.store.get_expectation_state(SCOPE))["private_waits"]) == 4
        clock.advance(hours=48)
        assert await rest(b) == p
        await withdraw(a, "e6")
        result = await rest(a)
        history = (await b.store.get_expectation_state(SCOPE))["private_waits"]
        assert len(history) == 3
        assert result["timing"]["habit"]["changes"] == 0
        assert result["timing"]["habit"]["excluded"] == 0
        await a.clear_expectations(SCOPE)
        assert "timing" not in await rest(a)
