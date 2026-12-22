"""Private repair under counterfactual costs, histories and opportunities."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.repair_intention import Option, replay
from kristina_brain.self_inquiry import Tick

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "repair_intention.py"))
day, history, forecast = DEMO["day"], DEMO["history"], DEMO["forecast"]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def x():
    return await DEMO["PREVIOUS"]["experiment"]()


def assess(x, **changes):
    args = dict(recall=x.recall, account=x.account, result=x.result, comparisons=x.judgments,
                valuations=(x.satisfaction, x.regret))
    args.update(changes)
    return x.pledged.evaluate(x.urgent, **args)


@pytest.fixture
def row(x):
    return forecast(assess(x))


def study(row, **changes):
    args = dict(preferences=history(row.impact), forecasts=(row,), ticks=DEMO["CLOCK"], at=day(93))
    args.update(changes)
    return replay(row.memory, row.impact, **args)


def test_approved_action_independent_of_personal_gain(row):
    r = study(row).current
    assert row.memory.approval is True and row.memory.regret == pytest.approx(0.6)
    assert {s.aim: s.net for s in r.scores} == pytest.approx({"reflect": 0.06, "practice": 0.03, "change-list": 0.12})
    assert r.full.selected == r.without_personal_gain.selected
    assert r.full.selected.aim == "change-list" and r.beneficiary == "proofreader"
    assert r.without_other_gain.selected.aim == "reflect"
    assert r.forecast.memory is row.memory and row.memory.with_event.acceptance is None


def test_no_promise_no_estimate_of_regret_no_requirement_to_feel_it(x):
    memory = x.control.evaluate(x.urgent, result=x.result, comparisons=x.judgments, valuations=(x.satisfaction,))
    row = forecast(memory)
    assert memory.approval and memory.regret is None
    assert study(row).current.full.reason == "unknown"
    r = study(replace(row, options=(Option("list", 0, 0, 0.8, 0.08),))).current
    assert r.full.selected.net == pytest.approx(0.12)
    assert r.without_other_gain.reason == "no_gain"
    zero = assess(x, valuations=(replace(x.regret, actual=x.regret.alternative),))
    assert study(forecast(zero)).current.full.selected.aim == "change-list"


def test_mixed_motives_can_each_suffice(row):
    mixed = Option("list", 0.9, 0, 0.8, 0.08)
    r = study(replace(row, options=(mixed, Option("reflect", 0.5, 0, 0, 0.04)))).current
    assert [c.selected.aim for c in (r.full, r.without_personal_gain, r.without_other_gain)] == ["list"] * 3
    assert [c.selected.net for c in (r.full, r.without_personal_gain, r.without_other_gain)] == pytest.approx(
        [0.30, 0.12, 0.10])


def test_ablation_keeps_adverse_effects_and_price(row):
    r = study(replace(row, options=(Option("list", -0.3, 0, 0.8, 0.08),))).current
    assert r.full.selected.net == r.without_personal_gain.selected.net == pytest.approx(0.08)
    assert r.without_other_gain.reason == "no_gain"
    bad = study(replace(row, options=(Option("worse", 0.3, 0, -1, 0),))).current
    assert bad.full.reason == bad.without_other_gain.reason == "no_gain"


def test_same_outcome_different_personal_history_and_no_default_preference(row):
    priors = history(row.impact, personal_wins=4)
    r = study(row, preferences=priors).current
    assert r.full.selected.aim == "reflect" and r.beneficiary is None
    assert study(row, preferences=(*reversed(priors), *priors)).current == r
    assert study(row, preferences=()).current.full.reason == "unknown"
    no_other = tuple(p for p in priors if p.supported_goal != "other")
    late = replace(priors[-1], known_at=row.impact.result.fact.case.act.event.at)
    assert study(row, preferences=(*no_other, late)).current.full.reason == "unknown"


def test_only_explicit_new_appraisal_changes_the_value_of_regard(x, row):
    revised = assess(x, comparisons=(*x.judgments, DEMO["PREVIOUS"]["reconsider"](x)))
    assert revised.approval is False and revised.regret == row.memory.regret
    changed = study(forecast(revised)).current
    assert changed.full.selected.aim == "change-list"
    assert changed.without_other_gain.selected.net == pytest.approx(0.08)
    assert changed.without_other_gain.selected.aim == "practice"
    assert changed.without_personal_gain.selected.aim == "change-list"


@pytest.mark.parametrize("fields,reason", [({"linked": None}, "unknown"), ({"burden": None}, "unknown"),
                                           ({"linked": False}, "unlinked"), ({"burden": 0}, "unlinked")])
def test_regret_cannot_establish_another_persons_burden(row, fields, reason):
    changed = replace(row, impact=replace(row.impact, **fields))
    r = study(changed).current
    assert r.full.reason == reason and r.beneficiary is None


def test_insufficient_capacity_limits_and_missing_predictions(row):
    for bound in ("limit", "capacity"):
        assert study(replace(row, **{bound: 0.01})).current.full.reason == "blocked"
        assert study(replace(row, **{bound: None})).current.full.reason == "unknown"
        assert study(replace(row, **{bound: 0.04})).current.full.selected.aim == "reflect"
    unknown = Option("unclear", 0, 0, None, 0.1)
    assert study(replace(row, options=(*row.options, unknown))).current.full.reason == "unknown"


def test_no_prompt_or_elapsed_time_can_supply_a_free_initiative(row):
    for trigger in ("prompt", "cue", None):
        ticks = (Tick(day(88), trigger), Tick(day(92), "free"))
        assert not study(row, ticks=ticks, at=day(130)).history
    assert not study(row, ticks=()).history
    assert not study(row, at=day(88)).history
    with pytest.raises(ValueError):
        study(row, at=row.memory.as_of)


def test_revision_needs_new_grounds_and_another_free_opportunity(row):
    newer = replace(row, version=2, basis="new-estimate", at=day(89), known_at=day(90), limit=0.04)
    first = study(row).current
    assert study(row, forecasts=(newer, row), at=day(90)).current == first
    pending = study(row, forecasts=(row, newer), at=day(91))
    assert pending.history == (first,) and pending.current is None
    final = study(row, forecasts=(newer, row, newer))
    assert final.history == (first, final.current) and final.current.full.selected.aim == "reflect"
    for invalid in ((newer,), (row, replace(newer, basis=row.basis)), (row, replace(row, limit=0))):
        with pytest.raises(ValueError):
            study(row, forecasts=invalid)


def test_equal_gains_never_break_a_tie_by_name_or_input_order(row):
    a = Option("a", 0, 0, 0.8, 0.08)
    b = Option("b", 0.8, 0, 0, 0.04)
    for options in ((a, b), (b, a)):
        r = study(replace(row, options=options)).current
        assert r.full.reason == "tie" and r.full.selected is None
        assert r.without_personal_gain.selected.aim == "a"
        assert r.without_other_gain.selected.aim == "b"


def test_impact_owner_recipient_and_result_cannot_be_substituted(row):
    with pytest.raises(ValueError):
        replace(row.impact, person=row.author)
    with pytest.raises(ValueError):
        replace(row, author="someone-else")
    with pytest.raises(ValueError):
        replace(row, impact=replace(row.impact, result=replace(row.impact.result, outcome="other-outcome")))
    with pytest.raises(ValueError):
        study(row, forecasts=(replace(row, impact=replace(row.impact, person="stranger")),))
    with pytest.raises(ValueError):
        study(replace(row, impact=replace(row.impact, person="stranger")), preferences=history(row.impact))


def test_no_recycling_even_withdrawn_or_pending_evidence(x):
    for when in (83, 84):
        withdrawn = replace(x.regret, revision=2, basis="withdrawal", at=day(when), known_at=day(when),
                            actual=None, alternative=None)
        memory = assess(x, valuations=(x.regret, withdrawn))
        row = forecast(memory)
        with pytest.raises(ValueError):
            study(replace(row, basis=withdrawn.basis))
        with pytest.raises(ValueError):
            study(replace(row, impact=replace(row.impact, basis=x.result.basis)))
        with pytest.raises(ValueError):
            study(row, preferences=(replace(history(row.impact)[0], basis=withdrawn.basis),))
