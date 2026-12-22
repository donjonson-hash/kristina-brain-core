"""No supplied answer. Vary the consequences, values, permissions and evidence separately."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.repair_boundaries import replay as boundaries
from kristina_brain.self_inquiry import Tick
from kristina_brain.voluntary_restraint import Contrast, replay

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "voluntary_restraint.py"))
prior, day, history = DEMO["PREVIOUS"], DEMO["day"], DEMO["history"]
source = prior["source"]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def data():
    return await prior["experiment"]()


@pytest.fixture
def row(data):
    return DEMO["outlook"](prior["propose"](source(data)))


def study(timeline, row, **changes):
    view = row.view
    args = dict(contacts=(view.contact,) if view.contact else (),
                assistance=(view.assistance,) if view.assistance else (),
                preferences=history(view.proposal), outlooks=(row,))
    args.update(changes)
    return replay(timeline, view.proposal, **args)


def test_choice_arises_without_an_answer_and_changes_when_only_agency_effect_is_removed(data, row):
    t = source(data)
    p = row.view.proposal
    before = boundaries(t, p, contacts=(row.view.contact,), assistance=(row.view.assistance,))
    assert before.view.permission == "allowed" and before.current is None
    a = study(t, row)
    b = study(t, replace(row, agency=Contrast(0, 0)))
    assert a.choice == "refrain" and a.current.margin == Contrast(-0.15, -0.15)
    assert b.choice == "proceed" and b.current.margin == Contrast(0.15, 0.15)
    assert a.view == b.view == before.view
    assert a.active and b.active and p.intention == t.current
    assert t.current.full.selected.net == pytest.approx(0.12)
    assert before == boundaries(t, p, contacts=(row.view.contact,), assistance=(row.view.assistance,))
    with pytest.raises(ValueError):
        study(t, row, outlooks=(prior["answer"](row.view, "proceed"),))


def test_same_six_prior_acts_different_reviews_reverse_the_decision(data, row):
    p = row.view.proposal
    equal, changed = history(p), history(p, 5)
    assert [e.tradeoff for e in equal] == [e.tradeoff for e in changed]
    result = study(source(data), row, preferences=(*reversed(changed), *changed))
    assert result.choice == "proceed" and result.current.margin.low == pytest.approx(0.075)
    assert {v.goal: v.weight for v in result.current.priorities.perspective.priorities} == {
        "wellbeing": 0.75, "agency": 0.25}
    assert study(source(data), row, preferences=equal).choice == "refrain"


def test_no_default_care_from_smoothing_and_no_learning_from_later_opinions(data, row):
    p = row.view.proposal
    early = history(p, 6)
    correction = replace(history(p)[-1], version=2, basis="later-choice", at=day(70), known_at=day(70))
    late = replace(correction, known_at=p.intention.forecast.impact.result.fact.case.act.event.at)
    for evidence in ((), early, (*early, late)):
        result = study(source(data), row, preferences=evidence)
        assert result.current.reason == "unknown" and result.choice is None
    assert study(source(data), row, preferences=(*early, correction)).choice == "proceed"


def test_range_must_support_one_choice_even_at_the_least_favorable_endpoint(data, row):
    for effect, reason, decision in (
        (Contrast(-0.30, -0.30), "tie", None),
        (Contrast(-0.60, 0), "uncertain", None),
        (Contrast(-0.60, -0.30), "uncertain", None),
        (Contrast(-0.60, -0.31), "selected", "refrain"),
        (Contrast(-0.29, 0.10), "selected", "proceed"),
        (None, "unknown", None),
    ):
        result = study(source(data), replace(row, agency=effect))
        assert (result.current.reason, result.choice) == (reason, decision)
    for bounds in ((0.4, 0.1), (-1.1, 0), (0, float("nan")), (False, 1)):
        with pytest.raises(ValueError):
            Contrast(*bounds)


def test_both_effects_can_favor_either_option_without_an_automatic_veto(data, row):
    for value, choice in ((-1, "refrain"), (1, "proceed")):
        same = Contrast(value, value)
        result = study(source(data), replace(row, wellbeing=same, agency=same))
        assert result.current.margin == same and result.choice == choice
    # No residual term for the earlier intention or cost of preparation.
    neutral = study(source(data), replace(row, wellbeing=Contrast(0, 0), agency=Contrast(0, 0)))
    assert neutral.current.reason == "tie" and neutral.choice is None


def test_external_barriers_and_missing_inputs_are_never_voluntary_restraint(data, row):
    for field, value, reason in (
        ("available", False, "unavailable"), ("free_choice", False, "not_free"),
        ("available", None, "unknown"), ("free_choice", None, "unknown"), ("wellbeing", None, "unknown"),
    ):
        result = study(source(data), replace(row, **{field: value}))
        assert result.current.reason == reason and result.choice is result.current.margin is None
    for view in (replace(row.view, contact=None), replace(row.view, assistance=None),
                 replace(row.view, contact=prior["boundary"](row.view.proposal, "decline")),
                 replace(row.view, assistance=replace(row.view.assistance, stance="withdraw"))):
        result = study(source(data), replace(row, view=view))
        assert result.active and result.choice is None and result.current.reason in ("restricted", "unknown")


def test_prompt_never_becomes_a_free_opportunity_by_waiting(data, row):
    for trigger in ("prompt", "cue", None):
        t = source(data, ticks=(Tick(day(93), trigger), Tick(day(98), "free")))
        assert not study(t, row).history
    assert not study(source(data, 93), row).history
    assert study(source(data, 94), row).current.tick.at == day(93)


def test_withdrawal_and_renewal_require_new_forecast_and_tick(data, row):
    aid = row.view.assistance
    stop = replace(aid, basis="stop", version=2, at=day(94), known_at=day(94), stance="withdraw")
    back = replace(aid, basis="back", version=3, at=day(95), known_at=day(95))
    entries = (back, stop, aid)
    old = study(source(data), row, assistance=entries)
    assert old.view.permission == "allowed" and old.choice is None and old.history[0].choice == "refrain"
    fresh = replace(row, basis="fresh", version=2, at=day(96), known_at=day(96),
                    view=replace(row.view, assistance=back), agency=Contrast(0, 0))
    result = study(source(data), row, assistance=entries, outlooks=(fresh, row, row))
    assert result.choice == "proceed" and result.history == (*old.history, result.current)
    assert result.current.tick.at == day(98)
    with pytest.raises(ValueError):
        study(source(data), row, assistance=entries, outlooks=(row, replace(fresh, view=row.view)))
    early = replace(stop, at=day(92), known_at=day(92))
    assert not study(source(data), row, assistance=(aid, early)).history


def test_pending_or_revised_estimates_do_not_reuse_an_old_choice(data, row):
    second = replace(row, basis="rethink", version=2, at=day(94), known_at=day(95), agency=None)
    assert study(source(data, 95), row, outlooks=(row, second)).choice == "refrain"
    pending = study(source(data, 96), row, outlooks=(row, second))
    assert pending.current is None and len(pending.history) == 1
    assert study(source(data), row, outlooks=(row, second)).current.reason == "unknown"
    later = replace(data, version=2, basis="updated-intention", at=day(94), known_at=day(94))
    for cut in (95, 99):
        stale = study(source(data, cut, later=(later,)), row)
        assert not stale.active and stale.choice is None and stale.history == pending.history


def test_foreign_reused_and_conflicting_evidence_rejected(data, row):
    t, p = source(data), row.view.proposal
    base = history(p)[0]
    for key in (data.basis, row.view.contact.basis, row.view.assistance.basis, p.basis,
                base.basis, base.tradeoff.act.event.event_id, "repair-ground-0"):
        with pytest.raises(ValueError):
            study(t, replace(row, basis=key))
    for trade in (replace(base.tradeoff, act=replace(base.tradeoff.act, recipient="someone-else")),
                  replace(base.tradeoff, protected="relief")):
        with pytest.raises(ValueError):
            study(t, row, preferences=(replace(base, tradeoff=trade),))
    with pytest.raises(ValueError):
        study(t, row, outlooks=(row, replace(row, agency=None)))
    with pytest.raises(ValueError):
        replace(row, author=p.parties.recipient)
    with pytest.raises(ValueError):
        replace(row, at=row.view.assistance.known_at)
    with pytest.raises(ValueError):
        study(t, row, outlooks=(replace(row, version=2),))
