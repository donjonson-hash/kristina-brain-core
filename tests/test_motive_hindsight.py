"""A later contradiction does not establish what could have been noticed earlier."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.forecast_evidence import Inference, Observation
from kristina_brain.motive_hindsight import EvidenceItem, inspect
from kristina_brain.self_inquiry import Tick

SECOND = timedelta(seconds=1)


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_hindsight

    return motive_hindsight


@pytest.fixture
async def base(demo):
    return await demo.motive_attribution.setup()


@pytest.fixture
async def early(demo, base):
    return await demo.inputs(base, "early")


@pytest.mark.parametrize("side", ["distance", "contact"])
async def test_same_fact_and_judgment_only_early_access_allows_detection(demo, side):
    base = await demo.motive_attribution.setup(side)
    a, b = [inspect(**await demo.inputs(base, name)).current for name in ("early", "late")]
    assert a.judgment == b.judgment and a.meaning == b.meaning and a.meaning.value == pytest.approx(0.4)
    assert a.observations[0].at == b.observations[0].at
    assert a.then == a.now == b.now == "refuted" and b.then == "unknown"
    assert (a.finding, b.finding) == ("detectable_then", "later_evidence")
    original = base[1][1].outcome.enacted.decision
    assert original.key == a.judgment.key != base[2].key
    assert original.experience.acceptance is None and not original.intent.allowed
    if side == "distance":
        assert original.intent.choice == "pause" and original.public is None
    else:
        assert original.public.meaning.content == {"farewell"} and not original.public.meaning.commitments


def test_remembering_understanding_and_unknown_are_independent(early):
    state = early["knowledge"]
    for context, reason in ((None, "unknown_then"), (replace(state, recalled=None), "unknown_then"),
                            (replace(state, understood=None), "unknown_then"),
                            (replace(state, recalled=False), "not_recalled"),
                            (replace(state, understood=False), "not_understood")):
        audit = inspect(**dict(early, knowledge=context)).current
        assert audit.finding == reason and audit.then == audit.now == "refuted"


async def test_inference_timing_conflicts_and_tentative_claims(demo, base):
    for scenario, expected in (("inference", "unverified"), ("simultaneous", "timing_unknown"),
                               ("conflict", "conflict"), ("correct", "supported"), ("tentative", "tentative")):
        args = await demo.inputs(base, scenario)
        audit = inspect(**args).current
        assert audit.finding == expected
        if scenario == "inference":
            assert audit.now == audit.then == "unknown" and not audit.observations
    args = await demo.inputs(base, "early")
    item, = args["evidence"]
    wrong = replace(item.record, positive=True)
    args.update(evidence=[replace(item, record=wrong)], knowledge=replace(args["knowledge"], sources=(wrong,)))
    assert inspect(**args).current.finding == "conflict"


def test_cannot_manufacture_knowledge_or_backdate_a_judgment(early):
    state, belief = early["knowledge"], early["judgment"]
    fake = replace(state, sources=(), recalled=None)
    with pytest.raises(ValueError, match="disagrees"):
        inspect(**dict(early, knowledge=fake))
    with pytest.raises(ValueError, match="checkpoint"):
        inspect(**dict(early, knowledge=replace(state, at=belief.claim.at)))
    decision = early["rows"][1].outcome.enacted.decision
    too_late = replace(belief.claim, known_at=decision.experience.view.at)
    with pytest.raises(ValueError, match="before the decision"):
        inspect(**dict(early, judgment=replace(belief, claim=too_late)))
    assert inspect(**dict(early, judgment=None)).status == "no_basis"


def test_exact_identity_provenance_and_immutable_history(early):
    item, = early["evidence"]
    claim = early["judgment"]
    with pytest.raises(ValueError):
        replace(claim, author="alex")
    with pytest.raises(ValueError):
        replace(item, record=replace(item.record, question=replace(item.record.question, predicate="wanted_contact")))
    for key in ("source_revision", "emotional_version", "decision_version"):
        wrong = replace(item, key=item.key.model_copy(update={key: 99}))
        with pytest.raises(ValueError, match="unrelated"):
            inspect(**dict(early, evidence=[wrong]))
    for basis in (early["initial"].basis, early["visits"][0].receipt, early["knowledge"].basis, claim.claim.basis):
        with pytest.raises(ValueError, match="reused"):
            inspect(**dict(early, evidence=[replace(item, record=replace(item.record, basis=basis))]))
    old = inspect(**early)
    with pytest.raises(ValueError, match="rewrite"):
        inspect(**dict(early, knowledge=replace(early["knowledge"], recalled=False)), previous=old)
    duplicate = {k: reversed(v + v) if k in ("rows", "ticks", "evidence", "comparisons", "preferences",
                                              "readings", "visits", "impressions") else v for k, v in early.items()}
    assert inspect(**duplicate, previous=old) == old


def test_first_opportunity_strict_cut_and_no_prompt_recovery(early):
    *clock, tick = early["ticks"]
    assert inspect(**dict(early, at=tick.at)).status == "pending"
    for trigger in ("prompt", "cue", None):
        ticks = [*clock, Tick(tick.at, trigger), Tick(tick.at + SECOND, "free")]
        r = inspect(**dict(early, ticks=ticks))
        assert r.status == ("unknown_trigger" if trigger is None else "prompted")
        assert r.historical is None


def test_evidence_after_review_can_suspend_but_not_replace_it(early):
    old = inspect(**early)
    tick = old.current.tick
    item, = early["evidence"]
    q = item.record.question
    at = tick.at
    guess = EvidenceItem(item.key, Inference("later-guess", at, at, q, True))
    assert inspect(**dict(early, evidence=[item, guess]), previous=old) == old
    later = EvidenceItem(item.key, Observation("later-observation", at, at, q, True))
    result = inspect(**dict(early, evidence=[item, later]), previous=old)
    assert result.status == "superseded" and result.current is None and result.historical == old.current
    with pytest.raises(ValueError, match="rewrite"):
        inspect(**early, previous=result)


async def test_withdrawal_before_or_after_review(demo, base):
    args = await demo.inputs(base, "withdrawn")
    tick = args["ticks"][-1]
    baseline = inspect(**dict(args, at=tick.at + SECOND))
    after = inspect(**args, previous=baseline)
    assert after.current is None and after.status == "superseded" and after.historical == baseline.current
    item = args["rows"][-1]
    earlier = replace(item.outcome.assessment, known_at=tick.at - SECOND)
    args["rows"][-1] = replace(item, outcome=replace(item.outcome, assessment=earlier))
    assert inspect(**args).historical is None
