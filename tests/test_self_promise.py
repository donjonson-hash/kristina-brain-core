"""No pledge by inference, including when the expected benefit is positive."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.self_inquiry import Tick
from kristina_brain.self_promise import _review, replay
from kristina_brain.self_regard import capture

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_promise.py"))
proposal, answer, hour, day = DEMO["proposal"], DEMO["answer"], DEMO["hour"], DEMO["day"]
pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def scene():
    async with DEMO["scenario"]() as scene:
        yield scene


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def favorable(scene):
    plan = scene.data.prospects[-1]
    initial = await scene.read(proposal(plan), at=hour(plan, 4))
    assert initial.status == "considered" and initial.promise is None
    return initial.review


async def test_wish_is_independent_of_an_intention_or_proposal(scene):
    plan = scene.data.prospects[-1]
    terms = proposal(plan)
    before = await replay(scene.engine, scene.data, wish=terms.wish, at=terms.wish.known_at)
    assert before.wish is None
    pending = await replay(scene.engine, scene.data, wish=terms.wish, at=day(80))
    assert pending.wish == terms.wish and pending.review is None and pending.promise is None
    data = replace(scene.data, outlooks=(replace(scene.data.outlooks[0], capacity=0.01),))
    result = await replay(scene.engine, data, wish=terms.wish, terms=terms, at=hour(plan, 4))
    assert result.wish == terms.wish and result.review.formation.intention is None
    assert result.review.readiness == "inactive" and result.promise is None


async def test_low_trust_preserves_both_wish_and_intention_before_the_later_pause(scene):
    plan = scene.data.prospects[-2]
    terms = proposal(plan)
    before = await scene.read(terms, at=hour(plan, 4))
    review = before.review
    assert review.trust == 0.25 and review.net == pytest.approx(-0.10)
    assert review.readiness == "unfavorable" and before.status == "considered"
    declined = await scene.read(terms, answer(review, "decline"))
    assert declined.status == "declined" and declined.promise is None
    assert declined.wish == terms.wish and declined.review == review
    assert declined.review.formation.intention.direction == "combine"
    assert declined.review.record.closer == ()
    blocked = await scene.read(terms, answer(review, "accept"))
    assert blocked.status == "not_ready" and blocked.promise is None


async def test_same_positive_review_can_end_in_silence_refusal_or_a_private_promise(scene, favorable):
    engine = scene.engine
    saved = await engine.memory_source("life", source_id="feedback")
    state = await engine.store.load_fast_state("life")
    assert favorable.trust == 0.4 and favorable.net == pytest.approx(0.05)
    terms = favorable.terms
    yes = answer(favorable, "accept")
    silent = await scene.read(terms)
    declined = await scene.read(terms, answer(favorable, "decline"))
    accepted = await scene.read(terms, yes, yes)
    assert (silent.status, declined.status, accepted.status) == ("expired", "declined", "promised")
    assert silent.review == declined.review == accepted.review == favorable
    assert silent.promise is None and declined.promise is None
    pledge = accepted.promise
    plan = terms.wish.prospect
    assert pledge.owner == pledge.beneficiary == plan.scene.study.observer != plan.scene.recipient
    assert (pledge.event, pledge.aim, pledge.at) == (plan.scene.event, "pause", hour(plan, 5))
    assert await engine.memory_source("life", source_id="feedback") == saved
    assert await engine.store.load_fast_state("life") == state


async def test_decision_requires_a_later_free_tick_and_explicit_voluntariness(scene, favorable):
    terms = favorable.terms
    plan = terms.wish.prospect
    yes = answer(favorable, "accept")
    early = await scene.read(terms, yes, at=hour(plan, 5))
    assert early.status == "pending" and early.promise is None
    uncertain = await scene.read(terms, replace(yes, voluntary=None))
    assert uncertain.status == "not_free" and uncertain.promise is None
    clock = tuple(replace(t, trigger="prompt") if t.at == hour(plan, 5) else t for t in scene.data.ticks)
    changed = replace(scene, data=replace(scene.data, ticks=(*clock, Tick(hour(plan, 6), "free"))))
    prompted = await changed.read(terms, yes)
    assert prompted.status == "not_free" and prompted.promise is None


async def test_expiry_and_prompted_first_review_cannot_be_reclaimed(scene):
    plan = scene.data.prospects[-1]
    terms = proposal(plan)
    late = await scene.read(replace(terms, close=hour(plan, 3)))
    assert late.status == "expired" and late.review is None
    clock = tuple(replace(t, trigger="cue") if t.at == hour(plan, 3) else t for t in scene.data.ticks)
    prompted = await replace(scene, data=replace(scene.data, ticks=clock)).read(terms)
    assert prompted.status == "not_free" and prompted.promise is None


async def test_retirement_between_review_and_answer_prevents_commitment(scene, favorable):
    plan = favorable.terms.wish.prospect
    row, = scene.data.outlooks
    later = replace(row, version=2, basis="new-limit", at=hour(plan, 4), known_at=hour(plan, 4), limit=0.01)
    changed = replace(scene, data=replace(scene.data, outlooks=(row, later)))
    result = await changed.read(favorable.terms, answer(favorable, "accept"))
    assert result.status == "stale" and result.promise is None


async def test_confirmed_action_closes_the_window_even_with_a_delayed_receipt(scene, favorable):
    plan = favorable.terms.wish.prospect
    receipt = DEMO["DEMO"]["choose"](plan.scene, 77, deadline=False)
    act = receipt.case.act
    earlier = replace(act, event=replace(act.event, at=hour(plan, 5)))
    receipt = replace(receipt, case=replace(receipt.case, act=earlier))
    updated = replace(scene, data=replace(scene.data, observations=(*scene.data.observations, receipt)))
    result = await updated.read(favorable.terms, answer(favorable, "accept"))
    assert result.status == "expired" and result.promise is None
    wrong = replace(receipt, case=replace(receipt.case, context="unrelated"))
    forged = replace(scene, data=replace(scene.data, observations=(*scene.data.observations, wrong)))
    with pytest.raises(ValueError):
        await forged.read(favorable.terms)


async def test_tie_missing_information_and_conflicting_aim_never_supply_authority(scene, favorable):
    terms, tick = favorable.terms, favorable.tick
    snapshot = await capture(scene.engine, scene.data, outlook_basis=terms.wish.prospect.outlook_basis,
                             context="manuscript", at=tick.at, forecasts=(scene.forecast,), positions=(scene.acceptance,))
    assert _review(snapshot, replace(terms, cost=0.10), tick).readiness == "tie"
    assert _review(snapshot, replace(terms, benefit=None), tick).readiness == "unknown"
    other = replace(terms, wish=replace(terms.wish, aim="continue"))
    assert _review(snapshot, other, tick).readiness == "unaligned"
    with pytest.raises(ValueError):
        replace(terms, burden=float("nan"))


async def test_first_opportunity_has_no_personal_history(scene):
    plan = scene.data.prospects[0]
    terms = proposal(plan)
    data = replace(scene.data, ticks=(*scene.data.ticks, Tick(hour(plan, 3), "free")))
    result = await replace(scene, data=data).read(terms, at=hour(plan, 4))
    assert result.review.trust is None and result.review.readiness == "unknown"
    assert result.promise is None


async def test_external_actor_conflicting_answers_and_reused_grounds_are_rejected(scene, favorable):
    terms, wish = favorable.terms, favorable.terms.wish
    yes = answer(favorable, "accept")
    for value in (wish, terms, yes):
        with pytest.raises(ValueError):
            replace(value, author=wish.prospect.scene.recipient)
    with pytest.raises(ValueError):
        await scene.read(terms, yes, answer(favorable, "decline"))
    with pytest.raises(ValueError):
        await scene.read(terms, scene.acceptance)
    for basis in (wish.basis, terms.basis, scene.acceptance.basis, scene.forecast.basis, wish.prospect.basis):
        with pytest.raises(ValueError):
            await scene.read(terms, replace(yes, basis=basis))
    with pytest.raises(ValueError):
        await scene.read(terms, replace(yes, review=replace(favorable, trust=1.0)))
    with pytest.raises(ValueError):
        replace(yes, at=favorable.tick.at)


async def test_foreign_subject_or_relabelled_prospect_cannot_borrow_prior_evidence(scene, favorable):
    terms = favorable.terms
    wish = terms.wish
    changed = replace(wish.prospect, scene=replace(wish.prospect.scene, context="other"))
    with pytest.raises(ValueError):
        await scene.read(replace(terms, wish=replace(wish, prospect=changed)))
    with pytest.raises(ValueError):
        await replay(scene.engine, scene.data, wish=wish, terms=proposal(scene.data.prospects[0]), at=day(80))
