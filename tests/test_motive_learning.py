"""Hold today's decision inputs fixed and vary only the history of personal consequences."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.ambivalence import Pair
from kristina_brain.cognitive_autonomy import Probe, Receipt, Refusal
from kristina_brain.motive_learning import Enactment, Outcome, decide
from kristina_brain.personal_value import Priority


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_learning

    return motive_learning


@pytest.fixture
async def trial(demo):
    return await demo.series("distance")


def run(demo, trial, values):
    acts, args = trial
    return decide(**args, outcomes=[demo.evaluate(acts[i], v) for i, v in enumerate(values)])


@pytest.mark.parametrize("side,control,alternative", [("distance", "speak", "pause"), ("contact", "pause", "speak")])
async def test_same_counts_different_sequence_and_one_held_out_turn(demo, side, control, alternative):
    trial = await demo.series(side)
    improving = run(demo, trial, [-1, -1, 1, 1])
    worsening = run(demo, trial, [1, 1, -1, -1])
    assert improving.contrast.present == worsening.contrast.present
    assert improving.contrast.present.decision.intent.choice == control
    assert improving.estimate == pytest.approx(12 / 19)
    assert improving.contrast.linked.decision.intent.choice == (alternative if side == "contact" else None)
    positive = run(demo, trial, [1, 1])
    assert positive.estimate == 0.75 and positive.contrast.linked.decision.intent.choice == alternative
    assert worsening.estimate == pytest.approx(3 / 28) and worsening.contrast.linked.reason == "chosen"
    assert worsening.contrast.linked.decision.intent.choice == control
    for pair in (improving.contrast, worsening.contrast):
        assert pair.trace.decision.intent.choice == control
        assert not pair.linked.decision.intent.allowed
        assert all(s in pair.present.scores for s in pair.linked.scores if s.aim in ("write_first", "plan_route"))


def test_unknown_cost_forecast_and_measured_loss_are_distinct(demo, trial):
    acts, args = trial
    unknown = demo.evaluate(acts[0], None)
    future = replace(unknown.assessment, priorities=(Priority("goal", 1, None, 1, 1),), expected_cost=0)
    partial = replace(future, priorities=future.priorities + (Priority("other", 1, 1, None, None),))
    for perspective in (future, partial):
        assert decide(**args, outcomes=[Outcome(acts[0], perspective)]).estimate is None
    for values in ([], [None], [0, None]):
        result = run(demo, trial, values)
        assert result.estimate is None and result.contrast.memory_gain == 0
        assert result.contrast.present.scores == result.contrast.linked.scores
    negative = run(demo, trial, [-1])
    assert negative.estimate == 0 and negative.timeline[-1].negative == 0.5
    assert run(demo, trial, [1, None, 0]).estimate == 0.5
    opposed = replace(future, priorities=(Priority("goal", 0.75, 1, -1, None), Priority("other", 0.25, -1, -1, None)))
    assert decide(**args, outcomes=[Outcome(acts[0], opposed)]).estimate == pytest.approx(1 / 3)


def test_duplicates_shuffled_input_and_simultaneous_actions(demo, trial):
    acts, args = trial
    first, second = demo.evaluate(acts[0], 1), demo.evaluate(acts[1], -1)
    result = decide(**args, outcomes=[first, second])
    assert result == decide(**args, outcomes=iter([second, first, first, second]))
    assert result.estimate == pytest.approx(1 / 6) and result.timeline[-1].negative == 0.5
    act = replace(acts[0].action, event=replace(acts[0].action.event, at=acts[1].action.event.at))
    tied = replace(acts[0], action=act, probe=Probe(acts[0].decision))
    row = demo.evaluate(tied, 1)
    merged = decide(**args, outcomes=[row, second])
    assert merged == decide(**args, outcomes=[second, row])
    assert len(merged.timeline) == 1 and merged.estimate == pytest.approx(1 / 4)


def test_as_of_revision_and_withdrawal_replace_one_vote_at_original_time(demo, trial):
    acts, args = trial
    first, second = demo.evaluate(acts[0], 1), demo.evaluate(acts[1], 1)
    cut = args["fact"].source.occurred_at
    revised = demo.evaluate(acts[0], -1, version=2, known_at=cut - timedelta(minutes=2))
    withdrawn = demo.evaluate(acts[0], None, version=3, known_at=cut - timedelta(minutes=1))
    late = demo.evaluate(acts[0], 1, version=4, known_at=cut)
    before = decide(**args, outcomes=[first, second])
    after = decide(**args, outcomes=[revised, first, second])
    assert before.estimate == 0.75 and after.estimate == 0.4
    assert after.timeline[0].evidence[0].version == 2 and len(after.timeline) == 2
    final = decide(**args, outcomes=[first, second, revised, withdrawn, late])
    assert final.timeline[0].evidence[0].version == 3 and final.timeline[0].negative == 0
    assert final.estimate == 0.5 and before.timeline[0].positive == 0.5
    for invalid in ([first, withdrawn], [first, demo.evaluate(acts[0], -1)],
                    [first, replace(second, assessment=replace(second.assessment, basis=first.assessment.basis))]):
        with pytest.raises(ValueError):
            decide(**args, outcomes=invalid)


async def test_directions_do_not_transfer_or_compensate_for_missing_current_evidence(demo, trial):
    contact, _ = await demo.series("contact")
    acts, args = trial
    outcomes = [demo.evaluate(a, 1) for a in acts[:2]]
    foreign = [demo.evaluate(a, -1) for a in contact]
    assert decide(**args, outcomes=foreign).estimate is None
    learned = decide(**args, outcomes=outcomes)
    assert learned == decide(**args, outcomes=outcomes + foreign)
    fresh, = args["rows"]
    for rows in ([], [replace(fresh, report=replace(fresh.report, contact_distance=Pair(1, 0)))],
                 [replace(fresh, known_at=fresh.known_at + timedelta(seconds=1))]):
        result = decide(**dict(args, rows=rows), outcomes=outcomes)
        assert result.estimate == 0.75 and result.contrast.reinforcement == 0 and not result.contrast.changed


async def test_delivery_is_required_for_speech_but_cannot_supply_a_personal_value(demo):
    acts, _ = await demo.series("contact")
    one = acts[0]
    probe = Probe(one.decision)
    scene = demo.scene

    def attempt(render):
        return probe.attempt(generator="fixture", render=render, assess=scene.annotate)

    def record():
        return Enactment(one.trace, one.fresh, one.committed, one.action, probe)

    for render in (lambda _: Refusal.REFUSED, scene.render_line(scene.WRITE), scene.render_line(scene.BYE)):
        result = attempt(render)
        with pytest.raises(ValueError, match="confirmed"):
            record()
    probe.record(Receipt(ticket=result.ticket, receipt_id="undelivered", delivered=False))
    with pytest.raises(ValueError, match="confirmed"):
        record()
    success = attempt(scene.render_line(scene.BYE))
    probe.record(Receipt(ticket=success.ticket, receipt_id="confirmed", delivered=True))
    assert record().delivery_id == "confirmed"
    assert (await demo.series("distance"))[0][0].delivery_id is None


def test_binding_enactment_and_independent_grounds(demo, trial):
    acts, args = trial
    one, other = acts[:2]
    probe = Probe(one.decision)
    with pytest.raises(ValueError):
        replace(one, probe=probe, committed=one.committed.model_copy(update={"decision_version": 9}))
    with pytest.raises(ValueError):
        replace(one, probe=probe, fresh=other.fresh)
    with pytest.raises(ValueError):
        replace(one, probe=probe, action=replace(one.action, aim="farewell"))
    with pytest.raises(ValueError):
        replace(one, probe=probe, action=replace(one.action, recipient="other"))
    with pytest.raises(ValueError):
        replace(one, probe=probe, fresh=replace(one.fresh, report=replace(one.fresh.report, contact_distance=Pair())))
    with pytest.raises(ValueError):
        Outcome(one, demo.evaluate(other, 1).assessment)
    with pytest.raises(ValueError):
        demo.evaluate(one, 1, known_at=one.action.event.at)
    row = demo.evaluate(one, 1)
    with pytest.raises(ValueError):
        decide(**args, outcomes=[replace(row, assessment=replace(row.assessment, basis=args["fact"].source.event_id))])
    with pytest.raises(ValueError):
        decide(**args, outcomes=[row, demo.evaluate(replace(one, probe=probe, action=replace(
            one.action, event=replace(one.action.event, event_id="another"))), 1)])

def test_original_decision_cannot_seed_two_episodes_or_be_used_as_its_own_basis(demo, trial):
    acts, args = trial
    one, two = acts[:2]
    row = demo.evaluate(one, 1)
    replayed = replace(two, trace=one.trace, fresh=replace(two.fresh, key=one.trace.decision.key),
                       probe=Probe(two.decision))
    with pytest.raises(ValueError, match="reused origin"):
        decide(**args, outcomes=[row, demo.evaluate(replayed, 1)])
    with pytest.raises(ValueError, match="independent basis"):
        decide(**args, outcomes=[replace(row, assessment=replace(row.assessment, basis=one.trace.decision.key.event_id))])


def test_exact_adjoining_decision_may_start_the_next_trace(demo, trial):
    acts, args = trial
    one = acts[0]
    earlier = demo.Trace(one.decision, replace(one.fresh, key=one.decision.key))
    rows = [replace(args["rows"][0], key=earlier.decision.key)]
    # Distance was taken, so the next unchosen side is now contact. No cross-training.
    adjusted = dict(args, trace=earlier, rows=rows, outcomes=[demo.evaluate(one, 1)])
    assert decide(**adjusted).estimate is None
    changed = replace(one.decision, version=one.decision.version + 1)
    other = demo.Trace(changed, replace(one.fresh, key=changed.key))
    with pytest.raises(ValueError, match="conflicting historical"):
        decide(**dict(adjusted, trace=other, rows=[replace(rows[0], key=changed.key)]))
