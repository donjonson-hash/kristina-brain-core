"""A proposition, a report about it and an inference have distinct evidential force."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.cognitive_input import load_fact
from kristina_brain.forecast_evidence import Inference, Observation, Question, Revision, collect, replay
from kristina_brain.self_inquiry import Tick
from kristina_brain.voluntary_restraint import Contrast

demo = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "forecast_evidence.py"))
day, prev, scene = demo["day"], demo["PREVIOUS"], demo["stage23"]
called = Question("square", "bella", "carlo", True, "fall", "ambulance-called")
taken = replace(called, predicate="transported")


@pytest_asyncio.fixture
async def engine():
    async with demo["journal"]() as core:
        yield core


async def test_call_repeated_inference_and_report_never_prove_transport(engine):
    call = Observation("call", day(1), day(1), called, True)
    guess = Inference("guess", day(2), day(2), taken, True)
    report = await demo["statement"](engine, taken, "gianni", "Его увезли.", when=3)
    rows = (call, guess, replace(guess, basis="again"), report, report)
    evidence = await collect(engine, rows, at=day(100))
    assert evidence.status(called) == "confirmed" and evidence.status(taken) == "unknown"
    assert len(evidence.records) == 4
    assert await collect(engine, reversed(rows), at=day(100)) == evidence
    assert await load_fact(engine, scope="square", source_id=report.fact.source.source_id) == report.fact


async def test_unseen_is_not_refuted_and_direct_contradictions_do_not_overwrite(engine):
    guess = Inference("unsure", day(1), day(1), taken, False)
    yes = Observation("first", day(2), day(4), taken, True)
    no = Observation("second", day(3), day(6), taken, False)
    rows = (no, yes, guess)
    assert (await collect(engine, rows, at=day(4))).status(taken) == "unknown"
    assert (await collect(engine, rows, at=day(5))).status(taken) == "confirmed"
    assert (await collect(engine, (guess, no), at=day(7))).status(taken) == "refuted"
    result = await collect(engine, rows, at=day(7))
    assert result.status(taken) == "conflict"
    for other in (replace(taken, episode="other-fall"), replace(taken, subject="other"),
                  replace(taken, observer="other"), replace(taken, synthetic=False)):
        assert result.status(other) == "unknown"


async def test_fact_must_match_exact_journal_source_and_annotation(engine):
    r = await demo["statement"](engine, taken, "gianni", "Его увезли.", when=3)
    altered = replace(r, fact=replace(r.fact, revision=r.fact.revision + 1))
    for rows in ((altered,), (r, replace(r, positive=False)), (r, replace(r, basis="copy"))):
        with pytest.raises(ValueError):
            await collect(engine, rows, at=day(5))
    with pytest.raises(ValueError):
        replace(r, question=replace(taken, observer="maria"))
    with pytest.raises(ValueError):
        replace(r, at=day(2))
    with pytest.raises(ValueError):
        await collect(engine, (r,), at=day(111))


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def data():
    return await scene["experiment"]()


@pytest_asyncio.fixture
async def revision(engine, data):
    p = scene["propose"](scene["source"](data))
    return await demo["feedback"](engine, prev["outlook"](p))


async def study(engine, data, change, cut=100, ticks=None, **updates):
    initial = change.previous
    v = initial.view
    t = scene["source"](data, cut, ticks=scene["CLOCK"] if ticks is None else ticks)
    options = dict(initial=initial, contacts=(v.contact,), assistance=(v.assistance,),
                   preferences=prev["history"](v.proposal), records=(change.testimony,), revisions=(change,))
    options.update(updates)
    return await replay(engine, t, v.proposal, **options)


async def test_feedback_is_not_a_decision_and_new_choice_is_not_an_observation(engine, data, revision):
    note = revision.testimony
    snapshot = await engine.memory_source(note.fact.scope, source_id=note.fact.source.source_id)
    early = await study(engine, data, revision, 95)
    informed = await study(engine, data, revision, 96)
    pending = await study(engine, data, revision, 98)
    final = await study(engine, data, revision, 99)
    assert not early.evidence.records and informed.evidence.records == (note,)
    assert early.decision == informed.decision and early.decision.choice == "refrain"
    assert not informed.revisions and pending.revisions == (revision,) and pending.decision.choice is None
    assert final.decision.choice == "proceed" and final.decision.view == early.decision.view
    first, last = final.decision.history
    assert first == early.decision.current and first.margin.low == pytest.approx(-0.15)
    assert last.tick.at == day(98) and last.margin.low == pytest.approx(0.15)
    assert last.outlook.wellbeing == first.outlook.wellbeing
    assert last.outlook.view.proposal.intention.full.selected.net == pytest.approx(0.12)
    assert final.evidence.status(note.question) == "unknown"
    assert await engine.memory_source(note.fact.scope, source_id=note.fact.source.source_id) == snapshot


async def test_no_implied_numeric_update_or_permission(engine, data, revision):
    original = await study(engine, data, revision, revisions=())
    assert original.decision.choice == "refrain"
    unsure = await study(engine, data, replace(revision, estimate=None))
    assert unsure.decision.current.reason == "unknown" and unsure.decision.choice is None
    aid = revision.previous.view.assistance
    revoked = replace(aid, basis="stop", version=2, at=day(97), known_at=day(97), stance="withdraw")
    blocked = await study(engine, data, revision, assistance=(aid, revoked))
    assert blocked.decision.view.permission == "withdrawn" and blocked.decision.choice is None
    assert len(blocked.decision.history) == 1
    prompted = await study(engine, data, revision, ticks=(*scene["CLOCK"][:1], Tick(day(98), "prompt"),
                                                        Tick(day(99), "free")))
    assert prompted.decision.choice is None and len(prompted.decision.history) == 1


async def test_no_substitution_of_speaker_dimension_proposal_or_origin(engine, revision):
    note = revision.testimony
    foreign = await demo["statement"](engine, note.question, "third-party", "Я так думаю.", key="third")
    for wrong in (foreign, replace(note, question=replace(note.question, predicate="transported")),
                  replace(note, question=replace(note.question, subject="someone-else")),
                  replace(note, question=replace(note.question, proposal=replace(note.question.proposal, content="v2")))):
        with pytest.raises(ValueError):
            replace(revision, testimony=wrong)
    with pytest.raises(ValueError):
        replace(revision, author="third-party")
    with pytest.raises(ValueError):
        replace(revision, testimony=Inference("guess", note.at, note.known_at, note.question, True))
    with pytest.raises(ValueError):
        replace(revision, at=note.known_at)


async def test_only_matching_evidence_can_revise_a_specific_version(engine, data, revision):
    old = revision.previous
    note = revision.testimony
    altered = replace(old, agency=Contrast(0, 0))
    for change in (dict(records=()), dict(initial=altered), dict(records=(replace(note, positive=False),)),
                   dict(revisions=(revision, replace(revision, estimate=None)))):
        with pytest.raises(ValueError):
            await study(engine, data, revision, **change)
    for key in (old.basis, old.view.assistance.basis, "prior-review-0", "repair-ground-0"):
        with pytest.raises(ValueError):
            await study(engine, data, replace(revision, testimony=replace(note, basis=key)))
    repeated = await study(engine, data, revision, revisions=(revision, revision))
    assert repeated.revisions == (revision,) and len(repeated.decision.history) == 2


async def test_second_revision_preserves_both_earlier_choices(engine, data, revision):
    old = revision.revised()
    note = await demo["statement"](engine, Question.about(old.view.proposal, "wellbeing"),
                                   old.view.proposal.parties.recipient, "Мне так труднее.", key="fatigue", when=99)
    note = replace(note, positive=False)
    second = Revision("second", day(101), day(101), old, old.author, note, Contrast(-0.4, -0.4))
    trace = await study(engine, data, revision, 105, (*scene["CLOCK"], Tick(day(103), "free")),
                        revisions=(second, revision), records=(note, revision.testimony))
    assert [item.choice for item in trace.decision.history] == ["refrain", "proceed", "refrain"]
    assert trace.decision.current.outlook.agency == old.agency
    assert trace.evidence.status(note.question) == "unknown"


async def test_one_observed_outcome_cannot_establish_a_counterfactual_difference(engine, revision):
    contrast = revision.testimony.question
    with pytest.raises(ValueError, match="counterfactual"):
        Observation("claimed-difference", day(101), day(101), contrast, True)
    actual = replace(contrast, predicate="selected-own-order", proposal=None)
    observed = Observation("verified-choice", day(101), day(101), actual, True)
    result = await collect(engine, (revision.testimony, observed), at=day(102))
    assert result.status(actual) == "confirmed" and result.status(contrast) == "unknown"
