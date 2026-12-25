"""A feeling is a recall cue, not a label for someone else's conduct."""

from dataclasses import replace
from datetime import timedelta
from fractions import Fraction
from pathlib import Path

import pytest

from kristina_brain.motive_selectivity import examine
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_selectivity

    return motive_selectivity


@pytest.fixture
async def trial(demo):
    return demo.inputs(await demo.motive_attribution.setup(), "wary")


@pytest.mark.parametrize("side", ["distance", "contact"])
async def test_same_history_opposite_selections_same_reason_to_doubt(demo, side):
    base = await demo.motive_attribution.setup(side)
    a, b = (examine(**demo.inputs(base, scenario)).current for scenario in ("wary", "warm"))
    assert a.prior == b.prior and a.history == b.history and a.control == b.control
    assert a.control.distance == 0 and a.emotional.distance == b.emotional.distance == Fraction(1, 2)
    assert a.doubt and b.doubt and len(a.omitted) == len(b.omitted) == 2
    assert set(a.emotional.selected).isdisjoint(b.emotional.selected)
    for audit, sign in ((a, -1), (b, 1)):
        assert [r.tone for r in audit.history if r.key in audit.emotional.selected] == [sign] * 4
        assert audit.prior.tick.at < audit.state.episode.at < audit.tick.at
        assert audit.prior.informed.judgment.delta == 3
        original = audit.prior.prior.attribution.target.outcome.enacted.decision
        assert original.experience.view.burden == 8 and original.experience.acceptance is None
        assert not original.intent.allowed
        if side == "distance":
            assert original.intent.choice == "pause" and original.public is None
        else:
            assert original.public.meaning.content == {"farewell"} and not original.public.meaning.commitments


async def test_real_imbalance_recency_and_membership_are_distinct(demo):
    base = await demo.motive_attribution.setup()
    heavy = examine(**demo.inputs(base, "negative_history")).current
    assert sum(r.tone == -1 for r in heavy.history) == 8
    assert heavy.emotional.distance == heavy.control.distance == Fraction(1, 5)
    assert not heavy.doubt
    recent = examine(**demo.inputs(base, "recent")).current
    assert recent.finding == "closer" and recent.control.distance == Fraction(1, 2)
    assert recent.emotional.distance == 0 and not recent.doubt
    changed = examine(**demo.inputs(base, "reordered")).current
    assert len(changed.omitted) == 4 and changed.finding == "membership" and not changed.doubt
    full = examine(**demo.inputs(base, "full")).current
    assert full.control.selected != full.emotional.selected and not full.omitted and not full.doubt
    for scenario in ("neutral", "both"):
        same = examine(**demo.inputs(base, scenario)).current
        assert same.control == same.emotional and same.finding == "unchanged"


def test_appraisal_sign_is_not_an_input_to_retrieval(trial):
    original = examine(**trial).current
    impressions = trial["impressions"]
    blank = [replace(r, tone=0) for r in impressions]
    neutral = examine(**dict(trial, impressions=blank)).current
    assert neutral.emotional.selected == original.emotional.selected
    assert neutral.control.selected == original.control.selected
    assert not neutral.doubt and neutral.finding == "membership"
    # Opposite deviations can be equally large. The change must not be hidden.
    signs = [1, 1, -1, -1, -1, -1, 1, -1, 1, 1]
    changed = [replace(r, tone=s) for r, s in zip(impressions, signs, strict=True)]
    equivalent = examine(**dict(trial, impressions=changed)).current
    assert equivalent.finding == "equal_distance" and equivalent.emotional.distance == Fraction(1, 4)
    assert not equivalent.doubt


def test_no_silent_exclusion_of_unknown_unavailable_or_late_records(trial):
    first, *rest = trial["impressions"]
    for missing in ([], [replace(first, tone=None)], [replace(first, known_at=trial["question"].opened_at)]):
        assert examine(**dict(trial, impressions=missing + rest)).status == "incomplete"
    state = trial["state"]
    partial = replace(state, episode=replace(state.episode, parts=state.episode.parts[:1]))
    assert examine(**dict(trial, state=partial)).status == "incomplete"
    question = replace(trial["question"], unavailable=(rest[-1].key,))
    assert examine(**dict(trial, question=question)).status == "incomplete"
    assert examine(**dict(trial, question=replace(question, cue=None))).status == "no_basis"
    with pytest.raises(ValueError, match="signed"):
        replace(first, tone=True)


def test_exact_binding_provenance_and_idempotent_replay(trial):
    expected = examine(**trial)
    repeated = {k: reversed(v + v) if k in ("impressions", "ticks", "rows", "preferences") else v
                for k, v in trial.items()}
    assert examine(**repeated) == expected
    first, *rest = trial["impressions"]
    for edit in (dict(recipient="another"), dict(source_revision=123), dict(emotional_version=123)):
        wrong = replace(first, key=first.key.model_copy(update=edit))
        with pytest.raises(ValueError, match="unrelated"):
            examine(**dict(trial, impressions=[wrong, *rest]))
    for basis in (trial["standard"].basis, rest[0].basis, trial["claim"].basis):
        with pytest.raises(ValueError, match="reused"):
            examine(**dict(trial, impressions=[replace(first, basis=basis), *rest]))
    with pytest.raises(ValueError, match="conflicting"):
        examine(**dict(trial, impressions=[first, replace(first, tone=-1), *rest]))
    with pytest.raises(ValueError, match="another topic"):
        examine(**dict(trial, state=replace(trial["state"], topic=replace(first.feelings.topic, observer="other"))))


def test_no_reclaimed_or_simultaneous_step(trial):
    clock = trial["ticks"]
    tick = clock[-1]
    assert examine(**dict(trial, at=tick.at)).status == "pending"
    for trigger in ("prompt", "cue", None):
        ticks = [*clock[:-1], Tick(tick.at, trigger), Tick(tick.at + timedelta(minutes=1), "free")]
        result = examine(**dict(trial, ticks=ticks))
        assert result.status == ("unknown_trigger" if trigger is None else "prompted")
        assert result.historical is None
    state = trial["state"]
    for point in clock[-2:]:
        simultaneous = replace(state, episode=replace(state.episode, at=point.at))
        assert examine(**dict(trial, state=simultaneous)).status == "incomplete"


async def test_later_withdrawal_keeps_only_the_historical_doubt(demo):
    base = await demo.motive_attribution.setup(scenario="withdrawn")
    trial = demo.inputs(base, "wary")
    assert examine(**trial).status == "no_basis"
    withdrawn = trial["rows"][-1]
    moment = trial["ticks"][-1].at + timedelta(minutes=1)
    later = replace(withdrawn, outcome=replace(withdrawn.outcome,
                                              assessment=replace(withdrawn.outcome.assessment, known_at=moment)))
    rows = [*trial["rows"][:-1], later]
    before = examine(**dict(trial, rows=rows, at=moment))
    after = examine(**dict(trial, rows=rows))
    assert before.current.doubt and after.status == "superseded"
    assert after.current is None and after.historical == before.current
