"""Selection is a private reference, with no forced winner or change to the earlier decision."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.motive_episode_choice import choose
from kristina_brain.motive_selectivity import examine
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_episode_choice

    return motive_episode_choice


@pytest.fixture
async def base(demo):
    return await demo.motive_attribution.setup()


@pytest.fixture
def trial(demo, base):
    return demo.inputs(base, "wary")


@pytest.mark.parametrize("side", ["contact", "distance"])
async def test_oldest_matching_record_outside_both_windows_and_no_social_change(demo, side):
    base = await demo.motive_attribution.setup(side)
    for name, sign, ordinal in (("wary", 1, 0), ("warm", -1, 1)):
        args = demo.inputs(base, name)
        intent = args["outlook"].target
        audit = intent.estimate.target
        original = audit.prior.prior.attribution.target.outcome.enacted.decision
        result = choose(**args)
        choice = result.current
        assert choice.outlook.target == intent and intent.seek_tone == sign
        assert choice.selected == audit.history[ordinal].key
        assert choice.selected not in (*audit.control.selected, *audit.emotional.selected)
        assert choice.evaluations[0].score == pytest.approx(0.62)
        assert len(choice.evaluations) == 5
        assert not original.intent.allowed and original.experience.acceptance is None
        if side == "distance":
            assert original.intent.choice == "pause" and original.public is None
        else:
            assert original.public.meaning.content == {"farewell"} and not original.public.meaning.commitments


def test_already_visible_matching_tone_is_excluded(demo, base):
    args = demo.motive_recall_intent.inputs(base, "wary")
    marks = args["impressions"]
    marks[0], marks[3] = replace(marks[0], tone=-1), replace(marks[3], tone=1)
    estimate = args.pop("estimate")
    audit = examine(**args).current
    assert audit.doubt and marks[3].key in audit.emotional.selected
    args["estimate"] = replace(estimate, target=audit)
    trial = demo.with_forecast(args, "wary")
    choice = choose(**trial).current
    assert {r.prospect.importance.key for r in choice.evaluations} == {marks[i].key for i in (2, 4, 6, 8)}
    o = trial["outlook"]
    first = o.prospects[0]
    extra = replace(first, importance=replace(first.importance, key=marks[3].key, basis="extra"))
    with pytest.raises(ValueError, match="already recalled"):
        choose(**dict(trial, outlook=replace(o, prospects=(*o.prospects, extra))))


def test_independent_levers_and_boundary_change_the_winner(demo, base, trial):
    baseline = choose(**trial).current
    for scenario, expected in (("importance", 0.46), ("chance", 0.44), ("cost", 0.54), ("limit", 0.62)):
        changed = choose(**demo.inputs(base, scenario)).current
        assert changed.selected == trial["impressions"][2].key != baseline.selected
        first, second = changed.evaluations[:2]
        assert first.score == pytest.approx(expected)
        assert first.eligible == (scenario != "limit") and second.eligible
        if scenario == "limit":
            assert second.prospect.cost == changed.outlook.target.estimate.limit


def test_no_forced_winner_and_no_loss_of_intention(demo, base):
    for scenario, reason in (("capacity", "blocked"), ("defer", "defer"), ("unknown", "incomplete"),
                             ("no_gain", "no_gain"), ("tie", "tie")):
        args = demo.inputs(base, scenario)
        outlook = args["outlook"]
        result = choose(**args).current
        assert result.outcome == reason and result.selected is None
        assert result.outlook.target.outcome == "seek"
        if scenario == "tie":
            reverse = replace(outlook, prospects=outlook.prospects[::-1])
            assert choose(**dict(args, outlook=reverse)).current == result
    assert choose(**demo.inputs(base, "rest")).status == "no_intent"


def test_incomplete_competition_replay_and_conflicting_evidence(trial):
    outlook = trial["outlook"]
    a, b, *rest = outlook.prospects

    def run(*options):
        return choose(**dict(trial, outlook=replace(outlook, prospects=options))).current

    assert run(b, *rest).outcome == "incomplete"
    assert run(replace(a, cost=None), b, *rest).outcome == "incomplete"
    assert run(replace(a, chance=None, cost=0.3), b, *rest).selected == b.importance.key
    assert run(*rest, b, a, a) == choose(**trial).current
    with pytest.raises(ValueError, match="conflicting"):
        run(a, replace(a, chance=0), b, *rest)
    for basis in (b.importance.basis, outlook.basis, trial["estimate"].basis, trial["impressions"][0].basis):
        with pytest.raises(ValueError, match="reused"):
            run(replace(a, importance=replace(a.importance, basis=basis)), b, *rest)


def test_forecasts_are_bound_to_owner_exact_version_and_separate_dates(trial):
    o = trial["outlook"]
    a, *rest = o.prospects
    mark = a.importance
    for patch in (dict(author="alex"), dict(at=o.target.tick.at)):
        with pytest.raises(ValueError):
            replace(o, **patch)
    for patch in (dict(author="alex"), dict(value=True), dict(value=float("inf"))):
        with pytest.raises(ValueError):
            replace(mark, **patch)
    for patch in (dict(source_revision=99), dict(emotional_version=9), dict(decision_version=9), dict(recipient="x")):
        wrong = replace(mark, key=mark.key.model_copy(update=patch))
        with pytest.raises(ValueError, match="unrelated"):
            choose(**dict(trial, outlook=replace(o, prospects=(replace(a, importance=wrong), *rest))))
    late = replace(mark, known_at=trial["question"].opened_at)
    with pytest.raises(ValueError, match="before the private question"):
        choose(**dict(trial, outlook=replace(o, prospects=(replace(a, importance=late), *rest))))
    with pytest.raises(ValueError, match="another intention"):
        choose(**dict(trial, estimate=replace(trial["estimate"], capacity=0.7)))


def test_no_choice_from_prompt_or_at_same_time(trial):
    *before, tick = trial["ticks"]
    assert choose(**dict(trial, at=tick.at)).status == "pending"
    for trigger in ("cue", "prompt", None):
        ticks = [*before, Tick(tick.at, trigger), Tick(tick.at + timedelta(minutes=1), "free")]
        r = choose(**dict(trial, ticks=ticks))
        assert r.status == ("unknown_trigger" if trigger is None else "prompted")
        assert r.historical is None
    for outlook in (None, replace(trial["outlook"], known_at=tick.at)):
        assert choose(**dict(trial, outlook=outlook)).status == "incomplete"
    repeated = {k: reversed(v + v) if k in ("ticks", "rows", "impressions", "preferences") else v
                for k, v in trial.items()}
    assert choose(**repeated) == choose(**trial)


async def test_withdrawal_between_intent_and_choice_or_after_choice(demo, trial):
    base = await demo.motive_attribution.setup(scenario="withdrawn")
    withdrawn = base[1][-1]
    original = choose(**trial).current
    for seconds in (-1, 1):
        moment = trial["ticks"][-1].at + timedelta(seconds=seconds)
        record = replace(withdrawn, outcome=replace(withdrawn.outcome,
                                                   assessment=replace(withdrawn.outcome.assessment, known_at=moment)))
        result = choose(**dict(trial, rows=[*trial["rows"], record]))
        assert result.current is None
        if seconds < 0:
            assert result.status == "no_intent" and result.historical is None
        else:
            assert result.status == "superseded" and result.historical == original
