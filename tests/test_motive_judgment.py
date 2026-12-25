"""A private wish may change what is recalled. It cannot supply the missing observations."""

from dataclasses import replace
from pathlib import Path

import pytest

from kristina_brain.motive_judgment import Judgment, compare
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_judgment

    return motive_judgment


@pytest.fixture
async def trial(demo):
    return demo.inputs(await demo.motive_attribution.setup(), "high")


@pytest.mark.parametrize("side", ["distance", "contact"])
async def test_only_attention_changes_on_the_same_private_question(demo, side):
    base = await demo.motive_attribution.setup(side)
    trial = demo.inputs(base, "high")
    original = trial["rows"][0].outcome.enacted
    decision = original.decision
    before = decision.intent, decision.public, decision.fact, decision.experience, original.delivery_id
    result = compare(**trial)
    pair = result.current
    assert pair.prior.current.tick.at < pair.question.opened_at < pair.tick.at
    assert pair.control.judgment is None and pair.changed
    assert len(pair.control.recalled) == 3 and {r.route for r in pair.control.recalled} == {"evidence", "linked"}
    assert pair.informed.judgment == Judgment(80, 2, 5)
    assert pair.informed.judgment.delta == 3
    assert len(pair.informed.recalled) == 5
    assert {r.key for r in pair.control.recalled} < {r.key for r in pair.informed.recalled}
    assert all(r.repeated for r in pair.control.recalled)
    assert {r.energy for r in pair.informed.recalled if not r.repeated} == {20, 80}
    assert pair.control.recalled[0] == pair.informed.recalled[0]
    assert pair.informed.recalled[0].key == decision.key
    assert pair.informed.recalled[0].burden == 8
    assert (decision.intent, decision.public, decision.fact, decision.experience, original.delivery_id) == before
    assert decision.experience.acceptance is None
    assert decision.experience.view.record.sample.ratings == demo.motive_attribution.Ratings(4, 7, 2)
    if side == "distance":
        assert decision.intent.choice == "pause" and decision.public is None and original.delivery_id is None
    else:
        assert decision.public.meaning.content == {"farewell"} and not decision.public.meaning.disclosed
    duplicate = {k: reversed(v + v) if k in ("rows", "ticks", "preferences") else v for k, v in trial.items()}
    assert compare(**duplicate) == result


async def test_same_recall_gives_same_judgment_even_without_a_wish(demo):
    base = await demo.motive_attribution.setup()
    rest = demo.inputs(base, "rest")
    idle = compare(**rest).current
    assert idle.prior.status == "rest" and idle.informed == idle.control and not idle.changed
    broad = compare(**demo.inputs(base, "broad")).current
    ordinary = compare(**dict(rest, question=broad.question)).current
    assert broad.prior.current and ordinary.prior.current is None
    assert broad.control == broad.informed == ordinary.informed == ordinary.control
    assert broad.informed.judgment == Judgment(80, 2, 5)
    low = compare(**demo.inputs(base, "low")).current
    assert low.informed.recalled == broad.control.recalled
    assert low.informed.judgment == Judgment(20, 5, 8)


async def test_absent_and_measured_zero_are_not_interchangeable(demo):
    trial = demo.inputs(await demo.motive_attribution.setup(scenario="energy_only"), "equal")
    pair = compare(**trial).current
    assert pair.control.judgment is None and pair.informed.judgment.delta == 0
    q = trial["question"]
    for edit in (dict(limit=4), dict(unavailable=(q.original.key,)), dict(cue=None), dict(energy=50)):
        pair = compare(**dict(trial, question=replace(q, **edit))).current
        assert pair.prior.current and pair.informed.judgment is None and not pair.changed
        if "cue" in edit:
            assert pair.control.recalled == pair.informed.recalled == ()


def test_missing_or_misbound_source_cannot_be_filled_from_the_panel(trial):
    q = trial["question"]
    missing = trial["rows"][8].outcome.enacted.decision.key
    pair = compare(**dict(trial, question=replace(q, unavailable=(missing,)))).current
    assert pair.prior.attribution.current.panel.repeat_delta == (3, 3)
    assert pair.informed.missing == (missing,) and pair.informed.judgment is None
    assert not pair.control.missing and len(pair.informed.recalled) == 4
    for edit in (dict(recipient="other"), dict(emotional_version=3), dict(source_revision=999)):
        with pytest.raises(ValueError, match="version"):
            compare(**dict(trial, question=replace(q, unavailable=(missing.model_copy(update=edit),))))
    for other in (replace(q, topic=replace(q.topic, observer="other")),
                  replace(q, original=replace(q.original, basis="other"))):
        with pytest.raises(ValueError, match="unrelated"):
            compare(**dict(trial, question=other))


def test_first_opportunity_and_strict_private_interval(trial):
    q, clock = trial["question"], trial["ticks"]
    assert compare(**dict(trial, at=clock[-2].at)).status == "pending"
    for trigger in ("cue", "prompt", None):
        ticks = [*clock[:-2], Tick(clock[-2].at, trigger), clock[-1]]
        result = compare(**dict(trial, ticks=ticks))
        assert result.historical is None and result.status == ("unknown_trigger" if trigger is None else "prompted")
    assert not compare(**dict(trial, ticks=[*clock, Tick(q.opened_at, "free")])).historical
    with pytest.raises(ValueError, match="conflicting"):
        compare(**dict(trial, ticks=[*clock, Tick(clock[-2].at, "prompt")]))
    for name in ("alone", "new_contact", "reward_expected"):
        for value in (None, not getattr(q, name)):
            changed = replace(q, **{name: value})
            assert compare(**dict(trial, question=changed)).status == "outside_protocol"
    earlier = replace(q, opened_at=clock[-5].at + (clock[-4].at - clock[-5].at) / 2)
    assert compare(**dict(trial, question=earlier)).status == "no_basis"


async def test_withdrawal_before_or_after_the_question(demo):
    trial = demo.inputs(await demo.motive_attribution.setup(scenario="withdrawn"), "withdrawn")
    early = compare(**trial)
    assert early.status == "superseded" and early.historical is None
    row = trial["rows"][-1]
    withdrawal = trial["ticks"][-1].at + demo.motive_fairness.MINUTE
    changed = replace(row, outcome=replace(row.outcome, assessment=replace(row.outcome.assessment, known_at=withdrawal)))
    later = dict(trial, rows=[*trial["rows"][:-1], changed])
    before = compare(**dict(later, at=withdrawal))
    after = compare(**later)
    assert before.current.changed and after.status == "superseded"
    assert after.historical == before.current and after.current is None
