"""Metamorphic controls and receipt-backed SQLite replays for the offline comparator."""
import json
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain import value_conflicts as vc
from kristina_brain.value_conflicts import VALUES, Part, Situation, _compare

ROOT = Path(__file__).parents[1]
PANEL = ROOT / "docs/experiments/2026-12-19-value-conflicts.json"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return run_path(str(ROOT / "examples" / "value_conflicts.py"))


@pytest.mark.parametrize("row", json.loads(PANEL.read_text(encoding="utf8")), ids=lambda row: row["id"])
def test_independent_scenarios_and_permutations(row):
    parts = tuple(Part(x["id"], tuple(x["effects"])) for x in row["actions"])
    expected = {(x,) for x in row["expected"]}
    for order in permutations(parts):
        result = _compare(Situation(order, 1), tuple(map(tuple, row["priority"])))
        assert set(result.possible) == expected
        assert (result.recommended is not None) == (len(expected) == 1)


def test_names_and_positions_cannot_supply_priority():
    parts = (Part("fly", (-1, 1, 0, 1)), Part("stay", (1, 1, 0, 0)), Part("wait", (-1, 0, -1, 0)))
    for sequence in permutations(parts):
        for columns in permutations(range(4)):
            # Translate the relative priority along with the two columns.
            options = tuple(Part("anon" + str(i), tuple(p.effects[j] for j in columns))
                            for i, p in enumerate(sequence))
            priority = (VALUES[columns.index(0)], VALUES[columns.index(3)])
            for edge, expected in ((priority, "stay"), (priority[::-1], "fly")):
                result = _compare(Situation(options, 1), (edge,))
                assert result.recommended == ("anon" + str([p.key for p in sequence].index(expected)),)


def test_credit_cannot_cancel_damage_or_invent_a_resource(demo):
    binary = demo["BINARY"]
    assert _compare(binary, ()).possible == (("fly",), ("stay",))
    assert _compare(demo["COMBINE"], ()).recommended == ("stay", "call")
    costly = replace(demo["CALL"], effects=(0, -1, 1, 1))
    result = _compare(Situation((demo["STAY"], demo["FLY"], costly), 2), ())
    assert result.recommended is None
    assert next(o.cost for o in result.options if len(o.plan) > 1) == ("honesty",)
    assert _compare(replace(binary, capacity=0), ()).status == "unavailable"


def test_shared_unknown_and_irrelevant_unknown_do_not_generate_false_choices():
    # Whether the base helps or hurts autonomy is shared by both versions of the plan.
    joint = Situation((Part("x", (None, 1, 0, 0)), Part("y", (-1, -1, -1, -1)),
                       Part("help", (0, 0, 1, 0), attach_to=("x",))), 2)
    result = _compare(joint, ())
    assert result.recommended == ("x", "help") and not result.relevant_unknowns
    assert result.worlds == 3 and result.orders == 24
    equal = _compare(Situation((Part("one", (1, 0, 0, 1)), Part("two", (1, 0, 0, 1))), 1), ())
    assert equal.tied and not equal.priority_sensitive and not equal.recommended


@pytest.mark.parametrize("part", [
    Part("fly", (1, 1, 1, 1)), Part("x", (True, 1, 1, 1)),
    Part("x", (1, 0, 1, 1), attach_to=("missing",)), Part("x", (1, 1, 1, 1), units=-1),
])
def test_invalid_inputs_cannot_substitute_for_a_decision(part, demo):
    with pytest.raises(ValueError):
        _compare(Situation((*demo["BINARY"].parts, part), 2), ())


async def test_supported_priorities_can_reverse_a_choice_and_expire(tmp_path, demo):
    rows = {r["id"]: r for r in await demo["replay"](tmp_path / "replay.db")}
    assert rows["empty"]["status"] == rows["lost_value"]["status"] == "no_basis"
    assert rows["open"]["possible"] == rows["one_report"]["possible"] == rows["withdrawn"]["possible"]
    assert rows["one_report"]["recommended"] is None
    assert rows["autonomy"]["recommended"] == rows["restart"]["recommended"] == ("stay",)
    priorities = [e for e in rows["autonomy"]["evidence"] if e["over"]]
    assert priorities == [dict(value="autonomy", over="closeness", sources=["line9", "line10"])]
    assert rows["cycle"]["status"] == "inconsistent" and not rows["cycle"]["possible"]
    assert rows["closeness"]["recommended"] == ("fly",)
    assert rows["unknown"]["relevant_unknowns"] == (("fly", "honesty"),)
    assert rows["fruitful_trip"]["recommended"] == ("fly",)


async def test_live_binding_and_source_withdrawal(tmp_path, demo):
    brain = demo["engine"](tmp_path / "binding.db")
    await brain.start()
    try:
        await demo["teach"](brain)
        request = dict(**demo["IDENTITY"], situation=demo["COMBINE"])
        state = await brain.store.get_expectation_state("demo")
        goals = await brain.goals("demo")
        view = await demo["preview"](brain, demo["COMBINE"])
        assert view.result.recommended == ("stay", "call")
        assert await view.is_current(brain, "demo", **request)
        assert not await view.is_current(brain, "other", **request)
        for change in (dict(observer_id="other"), dict(scene_id="other"), dict(situation=demo["BINARY"])):
            assert not await view.is_current(brain, "demo", **(request | change))
        assert state == await brain.store.get_expectation_state("demo") and goals == await brain.goals("demo")
        await brain.ingest_message(scope_id="demo", event_id="new", user_input="Планы изменились.")
        assert not await view.is_current(brain, "demo", **request)
        source = view.basis[0].grounds[0].statement
        entry = await brain.store.get_memory_entry("demo", source.source_id)
        await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
            source_id=source.source_id, source_revision=entry["source"]["revision"], zone="associative",
            interpretation_id="remove", meaning_id=None, expected_version=1,
        ))
        assert (await demo["preview"](brain, demo["COMBINE"])).result.status == "no_basis"
    finally:
        await brain.shutdown()


async def test_reset_in_flight_drops_basis_and_action(tmp_path, monkeypatch, demo):
    brain = demo["engine"](tmp_path / "reset.db")
    await brain.start()
    try:
        await demo["teach"](brain)
        discover = vc.discover_convictions

        async def reset(*args, **kwargs):
            found = await discover(*args, **kwargs)
            await brain.clear_expectations("demo")
            return found

        monkeypatch.setattr(vc, "discover_convictions", reset)
        result = await demo["preview"](brain, demo["COMBINE"])
        assert result.result.status == "stale" and not result.result.possible and not result.basis
    finally:
        await brain.shutdown()
