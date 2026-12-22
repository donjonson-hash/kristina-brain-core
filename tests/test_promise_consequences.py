"""One act, independent emotional contrasts, no second penalty for the same fact."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.self_inquiry import Tick

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "promise_consequences.py"))
day = DEMO["day"]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def x():
    return await DEMO["experiment"]()


def assess(x, **changes):
    args = dict(recall=x.recall, account=x.account, result=x.result, comparisons=x.judgments,
                valuations=(x.satisfaction, x.regret))
    args.update(changes)
    return x.pledged.evaluate(x.urgent, **args)


def test_coexistence_and_exact_contribution_of_one_choice(x):
    r = assess(x)
    assert r.audit.outcome == "deliberate_breach" and r.approval is True
    assert (r.satisfaction, r.regret) == pytest.approx((0.7, 0.6))
    assert (r.without_event.trust, r.with_event.trust) == pytest.approx((0.4, 2 / 6))
    assert (r.without_event.respect, r.with_event.respect) == pytest.approx((0.6, 4 / 6))
    assert x.pledged.frame.review.trust == 0.4
    assert r.with_event.acceptance is None
    assert r.audit.fact == x.result.fact == x.pledged.fact


def test_same_confirmed_choice_without_a_promise_has_no_breach_cost_to_trust(x):
    control = x.control.evaluate(x.urgent, result=x.result, comparisons=x.judgments, valuations=(x.satisfaction,))
    pledged = assess(x)
    assert control.audit.outcome == "no_promise" and control.regret is None
    assert control.audit.fact == pledged.audit.fact
    assert control.with_event == pledged.with_event and control.without_event == pledged.without_event
    assert control.satisfaction == pledged.satisfaction
    with pytest.raises(ValueError):
        x.control.evaluate(x.urgent, result=x.result, valuations=(x.regret,))


def test_confirmation_of_intent_does_not_prove_regret_or_disapproval(x):
    unconfirmed = assess(x, account=None, valuations=())
    acknowledged = assess(x, valuations=())
    explicit_zero = assess(x, valuations=(replace(x.regret, alternative=x.regret.actual),))
    assert unconfirmed.audit.outcome == "unmet" and acknowledged.audit.outcome == "deliberate_breach"
    assert unconfirmed.regret is acknowledged.regret is None and explicit_zero.regret == 0
    assert unconfirmed.with_event == acknowledged.with_event == explicit_zero.with_event
    with pytest.raises(ValueError):
        assess(x, account=None)


def test_action_and_its_predicted_utility_cannot_supply_an_outcome(x):
    missing = assess(x, result=None, comparisons=(), valuations=())
    assert missing.audit.outcome == "deliberate_breach" and missing.result is None
    assert missing.satisfaction is missing.approval is missing.regret is missing.with_event.respect is None
    assert missing.with_event.trust == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        assess(x, result=None)


def test_reconsidering_the_act_changes_respect_but_not_regret_trust_or_fact(x):
    first = assess(x)
    revision = DEMO["reconsider"](x)
    revised = assess(x, comparisons=(revision, *x.judgments))
    assert first.approval is True and revised.approval is False
    assert revised.with_event.respect == pytest.approx(2 / 6)
    assert revised.without_event == first.without_event
    assert revised.audit == first.audit and revised.result == first.result
    assert revised.with_event.trust == first.with_event.trust
    assert (revised.satisfaction, revised.regret) == (first.satisfaction, first.regret)
    waiting = assess(x, comparisons=(*x.judgments, replace(revision, known_at=day(84))))
    assert waiting.approval is None and waiting.with_event.respect == 0.6


def test_revised_and_withdrawn_regret_leave_the_result_and_decision_intact(x):
    first = assess(x)
    revision = replace(x.regret, revision=2, basis="later-regret", at=day(82), known_at=day(82), alternative=0.4)
    amended = assess(x, valuations=(revision, x.satisfaction, x.regret))
    assert amended.regret == pytest.approx(0.1)
    assert amended.history[:2] == first.history and amended.with_event == first.with_event
    withdrawn = replace(revision, actual=None, alternative=None)
    later = assess(x, valuations=(x.satisfaction, x.regret, withdrawn))
    assert later.regret is None and later.satisfaction == first.satisfaction and later.approval is True
    assert later.audit == first.audit and later.history[-1].valuation == withdrawn


def test_result_disappointment_can_coexist_with_approval_and_positive_regret(x):
    item = assess(x, valuations=(replace(x.satisfaction, actual=0.1), x.regret))
    assert item.approval is True and item.satisfaction == pytest.approx(-0.1)
    assert item.regret == pytest.approx(0.6)


def test_strict_cuts_and_prompts_do_not_create_private_evidence(x):
    late = replace(x.regret, known_at=day(84))
    assert assess(x, valuations=(late,)).regret is None
    future = replace(x.regret, known_at=day(85))
    assert assess(x, valuations=(future,)).history == ()
    clock = (*x.pledged.snapshot.clock, Tick(day(83), "prompt"))
    modified = replace(x.pledged, snapshot=replace(x.pledged.snapshot, clock=tuple(sorted(clock, key=lambda t: t.at))))
    pending = replace(x.regret, known_at=day(82))
    result = assess(replace(x, pledged=modified), valuations=(x.satisfaction, pending))
    assert result.regret is None and result.satisfaction == 0.7
    assert [r.valuation for r in result.history] == [x.satisfaction]


def test_invalid_chronology_versions_and_forged_attribution_fail(x):
    for change in (dict(author="creator"), dict(at=x.account.known_at), dict(actual=float("nan")),
                   dict(alternative=None), dict(revision=0)):
        with pytest.raises(ValueError):
            replace(x.regret, **change)
    for rows in ((replace(x.regret, revision=2),), (x.regret, replace(x.regret, actual=0.2)),
                 (x.regret, replace(x.regret, revision=2, basis="overlap"))):
        with pytest.raises(ValueError):
            assess(x, valuations=rows)
    with pytest.raises(ValueError):
        assess(x, valuations=(replace(x.regret, breach=replace(x.account, basis="other-account")),))
    with pytest.raises(ValueError):
        assess(x, result=replace(x.result, outcome="other-outcome"))
    forged = replace(x.result.fact, case=replace(x.result.fact.case, context="other"))
    with pytest.raises(ValueError):
        assess(x, result=replace(x.result, fact=forged), valuations=())


def test_duplicate_evidence_is_idempotent_but_one_basis_cannot_serve_two_roles(x):
    assert assess(x, comparisons=x.judgments[::-1] * 2,
                  valuations=(x.regret, x.satisfaction) * 2) == assess(x)
    for basis in (x.urgent.basis, x.recall.basis, x.account.basis, x.result.basis, x.satisfaction.basis,
                  x.judgments[0].basis, x.pledged.frame.promise.basis, x.pledged.frame.review.terms.basis):
        with pytest.raises(ValueError):
            assess(x, valuations=(x.satisfaction, replace(x.regret, basis=basis)))
    with pytest.raises(ValueError):
        assess(x, comparisons=(replace(x.judgments[0], basis=x.result.basis),))


def test_assessment_cannot_survive_prior_release_as_regret_for_breach(x):
    release = DEMO["DEMO"]["change"](x.pledged.frame, "release")
    result = assess(x, changes=(release,), recall=None, account=None, valuations=(x.satisfaction,))
    assert result.audit.outcome == "released" and result.regret is None
    assert result.satisfaction == 0.7 and result.with_event == assess(x).with_event
    with pytest.raises(ValueError):
        assess(x, changes=(release,), recall=None, account=None)
