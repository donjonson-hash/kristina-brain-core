"""Paired neutral-event replay with explicit controls for memory and current evidence."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.affect_shadow import Assessment
from kristina_brain.ambivalence import Pair
from kristina_brain.motive_choice import compare


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_choice

    return motive_choice


@pytest.fixture
async def scenario(demo):
    traces = await demo.origins()
    return traces, await demo.next_turn(traces[0])


def current(demo, trace, *, name=None, contact=0.8, distance=0.8):
    return demo.previous.sample(trace, name or demo.EVENT, 24, contact=contact, distance=distance)


def scores(formation):
    return {s.aim: s for s in formation.scores}


def equal_arms(pair):
    assert not pair.changed
    assert pair.reinforcement == 0
    assert pair.present.scores == pair.linked.scores
    assert pair.present.decision.intent == pair.linked.decision.intent
    assert pair.present.reason == pair.linked.reason


@pytest.mark.parametrize("index,baseline,target", [(0, "speak", "pause"), (1, "pause", "speak")])
def test_same_turn_can_reverse_either_way_without_forcing_resolution(demo, scenario, index, baseline, target):
    traces, turn = scenario
    trace = traces[index]
    args = demo.inputs(turn, state=demo.scene.BASE if index == 0 else demo.QUIET)
    event = current(demo, trace)
    control = trace.decision
    assert control.intent.choice == baseline
    assert turn[0].source.occurred_at - control.experience.view.at == timedelta(hours=24)
    choices = []
    for i, gain in enumerate(demo.GAINS):
        args.update(memory_gain=gain, first_version=3*i + 1)
        pair = compare(trace, [event], **args)
        assert pair.present.decision.intent.choice == baseline
        assert pair.present.decision.fact == pair.linked.decision.fact == turn[0]
        assert pair.present.decision.experience == pair.linked.decision.experience == turn[1]
        assert pair.present.evidence_ids == pair.linked.evidence_ids == pair.baseline.evidence_ids
        assert len({a.decision.version for a in (pair.baseline, pair.present, pair.linked)}) == 3
        if gain == 0:
            equal_arms(pair)
        if gain in (0.25, 0.5):
            assert pair.linked.reason == "ambiguous" and pair.linked.decision.public is None
        for aim in ("write_first", "plan_route"):
            assert scores(pair.linked)[aim] == scores(pair.present)[aim] == scores(pair.baseline)[aim]
        for part in (pair.present, pair.linked):
            assert not part.decision.intent.allowed
            if part.decision.public:
                assert part.decision.public.recipient == "alex"
                assert not part.decision.public.meaning.disclosed and not part.decision.public.meaning.commitments
        choices.append(pair.linked.decision.intent.choice)
    assert choices == [baseline, None, None, target, target]
    assert trace.decision == control and trace.initial == (0.65 if index == 0 else 0.85)


def test_fresh_input_is_not_itself_a_memory_effect(demo, scenario):
    traces, turn = scenario
    trace = traces[0]
    args = demo.inputs(turn)
    event = current(demo, trace)
    linked = compare(trace, [event], **args)
    for amount in (0, None, 0.1):
        old = replace(trace.before.report, contact_distance=Pair(0.85, amount))
        altered = replace(trace, before=replace(trace.before, report=old))
        pair = compare(altered, [event], **args)
        assert pair.present == linked.present and pair.present.scores != pair.baseline.scores
        assert pair.linked.decision.intent.choice == "speak"
        if amount:
            assert pair.reinforcement > 0 and not pair.changed
        else:
            equal_arms(pair)
    undecided = traces[2]
    assert undecided.decision.intent.choice is None
    equal_arms(compare(undecided, [current(demo, undecided)], **args))
    assert linked.changed and linked.linked.decision.intent.choice == "pause"


def test_memory_alone_wrong_event_missing_and_delayed_evidence_are_inert(demo, scenario):
    traces, turn = scenario
    trace = traces[0]
    args = demo.inputs(turn)
    previous = demo.previous.measurements(trace)
    event = current(demo, trace)
    other = current(demo, trace, name="same-instant")
    too_late = replace(event, known_at=event.known_at + timedelta(microseconds=1))
    for extra in ([], [other], [too_late], [current(demo, trace, distance=0)],
                  [current(demo, trace, distance=None), other]):
        pair = compare(trace, [*previous, *extra], **args)
        equal_arms(pair)
    stale = compare(trace, previous, **args)
    assert stale.fresh is None and stale.baseline.scores == stale.present.scores
    # Even identical positive reports cannot accumulate multiple times.
    assert compare(trace, [event, event, *previous], **args) == compare(trace, [*previous, event], **args)


def test_different_keys_or_conflicting_readings_fail_closed(demo, scenario):
    (trace, pause, _), turn = scenario
    args = demo.inputs(turn)
    row = current(demo, trace)
    for key, value in (("decision_version", 4), ("source_revision", 3), ("emotional_version", 5),
                       ("source_id", "different")):
        with pytest.raises(ValueError, match="distinct later"):
            compare(trace, [replace(row, key=row.key.model_copy(update={key: value}))], **args)
    with pytest.raises(ValueError, match="distinct later"):
        compare(trace, [current(demo, pause)], **args)
    with pytest.raises(ValueError, match="conflicting"):
        compare(trace, [row, current(demo, trace, distance=0.2)], **args)
    with pytest.raises(ValueError, match="simultaneous"):
        compare(trace, [row, current(demo, trace, name="other", distance=0.2)], **args)
    with pytest.raises(ValueError, match="reused"):
        compare(trace, [demo.previous.sample(trace, demo.EVENT, 23, distance=1)], **args)


def test_topic_relationship_and_neutral_source_must_match(demo, scenario):
    (trace, _, _), turn = scenario
    args = demo.inputs(turn)
    fact, experience = turn
    view = experience.view
    row = current(demo, trace)
    for field, value in (("source_id", "turn"), ("author_id", "other"), ("kind", "confirmed"),
                         ("observer_id", "other"), ("event_id", "bye")):
        wrong = replace(fact, source=fact.source.model_copy(update={field: value}))
        with pytest.raises(ValueError, match="later synthetic"):
            compare(trace, [row], **dict(args, fact=wrong))
    for wrong_view in (replace(view, status="withdrawn"), replace(view, record=replace(view.record, topic="other")),
                       replace(view, record=replace(view.record, recorded_at=view.at))):
        with pytest.raises(ValueError, match="neutral"):
            compare(trace, [row], **dict(args, experience=replace(experience, view=wrong_view)))
    frame = args["frame"]
    parts = (Assessment("frustration", 1.0, "chris", focus="alex"),)
    step = replace(frame.step, episode=replace(frame.step.episode, parts=parts))
    with pytest.raises(ValueError, match="neutral"):
        compare(trace, [row], **dict(args, frame=replace(frame, step=step)))


def test_bounds_and_zero_weight_restore_existing_decision(demo, scenario):
    (trace, _, _), turn = scenario
    args = demo.inputs(turn)
    row = current(demo, trace)
    result = compare(trace, iter([row]), **dict(args, present_gain=0, memory_gain=0, history=iter(args["history"])))
    equal_arms(result)
    assert result.present.scores == result.baseline.scores
    for gain in ("memory_gain", "present_gain"):
        for value in (True, -0.01, 1.01, float("nan")):
            with pytest.raises(ValueError):
                compare(trace, [row], **dict(args, **{gain: value}))
