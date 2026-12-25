"""Recognition, private desire and contact must remain independently observable."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from kristina_brain.motive_fairness import replay
from kristina_brain.preference_change import Position
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_fairness

    return motive_fairness


@pytest.fixture
async def trial(demo):
    return demo.inputs(await demo.previous.setup(), "fairness")


@pytest.mark.parametrize("side", ["distance", "contact"])
async def test_same_recognition_can_lead_to_distinct_private_motives(demo, side):
    base = await demo.previous.setup(side)
    original = base[1][0].outcome.enacted
    decision = original.decision
    before = decision.fact, decision.experience, decision.intent, decision.public, original.delivery_id
    runs = {name: replay(**demo.inputs(base, name)) for name in ("fairness", "rest", "relief", "tie", "missing")}
    winner = runs["fairness"]
    assert winner.status == "wish" and winner.current is winner.formed
    wish = winner.current
    assert wish.recognition.qualification.parent.key == decision.key
    assert wish.recognition.qualification.tick.at < wish.recognition.tick.at < wish.tick.at
    assert {p.goal: p.weight for p in wish.priorities.perspective.priorities} == pytest.approx(
        {"fairness": 4 / 9, "rest": 3 / 9, "relief": 2 / 9})
    for name, status in (("rest", "rest"), ("relief", "relief"), ("tie", "tie"), ("missing", "incomplete")):
        other = runs[name]
        assert other.attribution == winner.attribution and other.recognition == wish.recognition
        assert other.status == status and other.formed is None
    assert (decision.fact, decision.experience, decision.intent, decision.public, original.delivery_id) == before
    assert decision.experience.acceptance is None and decision.experience.view.burden == 8
    assert decision.experience.view.record.sample.ratings == demo.previous.Ratings(4, 7, 2)
    if side == "distance":
        assert decision.intent.choice == "pause" and decision.public is None and original.delivery_id is None
    else:
        assert decision.public.meaning.content == {"farewell"}
        assert not decision.public.meaning.commitments and not decision.public.meaning.disclosed
    with pytest.raises(FrozenInstanceError):
        wish.aim = "apologize"


def test_no_shortcut_from_new_interpretation_to_a_moral_requirement(trial):
    original = trial["standard"]
    start = trial["rows"][0].outcome.enacted.trace.decision.fact.source.occurred_at
    for standard in (None, replace(original, adopted_freely=False), replace(original, adopted_freely=None),
                     replace(original, known_at=start)):
        report = replay(**dict(trial, standard=standard))
        assert report.attribution.current and report.status == "no_standard"
        assert not report.recognition and not report.current
    with pytest.raises(ValueError, match="own dated"):
        replace(original, author="alex")
    with pytest.raises(ValueError, match="unrelated"):
        replay(**dict(trial, standard=replace(original, topic=replace(original.topic, recipient="elsewhere"))))
    with pytest.raises(ValueError, match="reused"):
        replay(**dict(trial, standard=replace(original, basis=trial["claim"].basis)))


def test_distinct_strict_ticks_and_no_reclamation_of_a_prompted_step(trial):
    clock = trial["ticks"]
    recognition, desire = clock[-3:-1]
    before = replay(**dict(trial, at=recognition.at))
    between = replay(**dict(trial, at=desire.at))
    assert before.attribution.current and before.status == "pending" and not before.recognition
    assert between.recognition and between.status == "pending" and between.current is None
    for step in (recognition, desire):
        for trigger in ("prompt", "cue", None):
            changed = [Tick(step.at, trigger) if t == step else t for t in clock]
            result = replay(**dict(trial, ticks=changed))
            assert result.status == ("unknown_trigger" if trigger is None else "prompted")
            assert (result.recognition is not None) == (step == desire)
            assert result.current is None and not result.formed
    with pytest.raises(ValueError, match="conflicting"):
        replay(**dict(trial, ticks=[*clock, Tick(desire.at, "prompt")]))


def test_past_comparisons_are_free_versioned_and_frozen_before_the_incident(trial, demo):
    first, *others = trial["preferences"]
    start = trial["rows"][0].outcome.enacted.trace.decision.fact.source.occurred_at

    def using(*items):
        return replay(**dict(trial, preferences=items))

    for change in (replace(first.tradeoff, free_choice=None), replace(first.tradeoff, free_choice=False)):
        assert using(replace(first, tradeoff=change), *others).status == "incomplete"
    assert using(replace(first, known_at=start), *others).status == "incomplete"
    withdrawn = replace(first, basis="withdraw-preference", version=2, at=first.at + demo.MINUTE,
                        known_at=first.at + demo.MINUTE, position=Position(None))
    assert using(first, withdrawn, *others).status == "incomplete"
    late = replace(withdrawn, known_at=start)
    assert using(first, late, *others) == using(first, *others)
    cycle = replace(others[0], position=Position(frozenset({others[0].tradeoff.alternative})))
    result = using(first, cycle, others[1])
    assert result.status == "conflict" and result.recognition and not result.formed
    with pytest.raises(ValueError, match="independent"):
        using(replace(first, basis=trial["standard"].basis), *others)
    with pytest.raises(ValueError, match="independent"):
        using(replace(first, basis=trial["rows"][-1].outcome.assessment.basis), *others)
    foreign = replace(first.tradeoff.act, recipient="other")
    with pytest.raises(ValueError, match="relationship"):
        using(replace(first, tradeoff=replace(first.tradeoff, act=foreign)), *others)
    duplicate = {k: reversed(v + v) if k in ("preferences", "rows", "ticks") else v for k, v in trial.items()}
    assert replay(**duplicate) == replay(**trial)


async def test_no_qualification_or_no_prior_claim_cannot_create_a_wish(demo):
    for scenario in ("open", "request_only", "prompt"):
        result = replay(**demo.inputs(await demo.previous.setup(scenario=scenario), "fairness"))
        assert result.status == "no_revision" and result.recognition is None and result.current is None


async def test_order_of_withdrawal_preserves_only_steps_actually_reached(demo):
    trial = demo.inputs(await demo.previous.setup(scenario="withdrawn"), "withdrawn")
    withdrawn = trial["rows"][-1].outcome.assessment.known_at
    before = replay(**dict(trial, at=withdrawn))
    after = replay(**trial)
    assert before.current and after.status == "superseded" and after.current is None
    assert after.formed == before.formed and after.recognition == before.recognition
    # Withhold the second opportunity until the qualification has been invalidated.
    clock = trial["ticks"][:-2] + [Tick(withdrawn + demo.MINUTE, "free")]
    delayed = replay(**dict(trial, ticks=clock))
    assert delayed.status == "superseded" and delayed.recognition == before.recognition
    assert delayed.formed is None
