"""Private access, independent channels, immutable source, chronological evidence."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.ambivalence import Pair
from kristina_brain.motive_reexperience import replay
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_reexperience

    return motive_reexperience


@pytest.fixture
async def base(demo):
    return await demo.motive_attribution.setup()


@pytest.fixture
async def trial(base, demo):
    return await demo.inputs(base, "timeline")


@pytest.mark.parametrize("side", ["contact", "distance"])
async def test_new_state_same_source_and_no_change_to_earlier_decision(demo, side):
    args = await demo.inputs(await demo.motive_attribution.setup(side), "timeline")
    choice = args["visits"][0].target
    original = args["impressions"][0]
    decision = args["rows"][0].outcome.enacted.decision
    assert original.key == choice.selected == decision.key
    experience = decision.experience
    result = replay(**args)
    assert [r.version for r in result.history] == [1, 2, 3]
    assert result.original == original and original.feelings.feelings() == Pair(0.9, 0.1)
    assert [r.after.first for r in result.history] == pytest.approx([0.748, 0.86, 0.944])
    assert [r.after.second for r in result.history] == pytest.approx([0.908, 0.54, 0.172])
    assert result.current == result.history[-1]
    assert result.history[0].applied.second == pytest.approx(0.008)
    assert result.history[0].after.overlap == pytest.approx(0.748)
    assert experience.view.burden == 8 and experience.acceptance is None and not decision.intent.allowed
    if side == "distance":
        assert decision.intent.choice == "pause" and decision.public is None
    else:
        assert decision.public.meaning.content == {"farewell"} and not decision.public.meaning.commitments


async def test_no_recursive_reinforcement_and_zero_control(base, demo):
    same = replay(**await demo.inputs(base, "same"))
    first, second = same.history
    assert first.visit.receipt != second.visit.receipt and first.after == second.after
    zero = replay(**await demo.inputs(base, "zero")).current
    assert zero.before == zero.after == first.before and zero.applied == Pair(0, 0)
    mirror = replay(**await demo.inputs(base, "reverse"))
    assert mirror.original.key != same.original.key
    assert mirror.history[0].after == Pair(first.after.second, first.after.first)


async def test_a_saturated_axis_retains_the_impulse_without_overflow(base, demo):
    r = replay(**await demo.inputs(base, "ceiling")).current
    assert r.before.first == r.after.first == 1 and r.applied.first == 0
    assert r.impulse.first == r.residual.first == pytest.approx(0.72)
    assert r.after.second == pytest.approx(0.816)
    assert r.applied.second + r.residual.second == pytest.approx(r.impulse.second)


async def test_missing_opening_failed_access_and_unknown_state_are_distinct(base, demo):
    for name, status in (("tie", "no_choice"), ("pending", "pending"),
                         ("unavailable", "unavailable"), ("partial", "incomplete")):
        result = replay(**await demo.inputs(base, name))
        assert result.status == status and result.current is None and not result.history
        assert (result.original is None) == (name == "tie")


def test_failed_attempt_cannot_erase_a_version_or_reuse_it_as_current(trial):
    a, b, c = trial["visits"]
    failed = replace(b, receipt=None, strength=None)
    attempt = replay(**dict(trial, visits=[a, failed, c], at=c.known_at))
    assert attempt.status == "unavailable" and attempt.current is None and len(attempt.history) == 1
    later = replay(**dict(trial, visits=[a, failed, c]), previous=attempt)
    assert len(later.visits) == 3 and later.current.version == 2 and later.current.visit == c
    assert later.history[0] == attempt.history[0]
    unknown = replay(**dict(trial, visits=[a, replace(b, strength=None)]))
    assert unknown.status == "incomplete" and unknown.history == attempt.history and unknown.current is None


def test_strict_cut_order_idempotence_and_prefix_integrity(trial):
    a, b, c = trial["visits"]
    at = replay(**dict(trial, at=a.known_at))
    assert not at.history and at.status == "pending"
    first = replay(**dict(trial, at=b.known_at), previous=at)
    assert first.visits == (a,)
    final = replay(**trial, previous=first)
    assert replay(**dict(trial, visits=[c, a, b, a])) == final
    assert replay(**dict(trial, at=b.known_at, visits=[a, replace(b, strength=0.3)])) == first
    with pytest.raises(ValueError, match="rewrite"):
        replay(**dict(trial, visits=[replace(a, strength=0.3), b, c]), previous=first)
    with pytest.raises(ValueError, match="rewrite"):
        replay(**dict(trial, visits=[]), previous=first)
    with pytest.raises(ValueError, match="conflicting"):
        replay(**dict(trial, visits=[a, replace(a, strength=0.2)]))
    with pytest.raises(ValueError, match="consecutive"):
        replay(**dict(trial, visits=[a, c]))


def test_no_borrowed_receipts_states_or_authority(trial):
    a, b, _ = trial["visits"]
    for patch in (dict(author="alex"), dict(strength=True), dict(strength=float("nan")),
                  dict(receipt=None), dict(key=a.key.model_copy(update={"emotional_version":99})),
                  dict(key=trial["impressions"][2].key), dict(request=Tick(a.request.at, "prompt")),
                  dict(known_at=a.request.at), dict(before=replace(a.before, topic=replace(a.before.topic, name="x")))):
        with pytest.raises(ValueError):
            replace(a, **patch)
    with pytest.raises(ValueError, match="unverified"):
        replay(**dict(trial, ticks=[t for t in trial["ticks"] if t != a.request]))
    for patch in (dict(receipt=a.receipt), dict(basis=trial["outlook"].basis),
                  dict(basis=trial["impressions"][2].basis),
                  dict(before=replace(b.before, episode=replace(b.before.episode, event_id=a.before.episode.event_id)))):
        with pytest.raises(ValueError, match="reused"):
            replay(**dict(trial, visits=[a, replace(b, **patch)]))
    with pytest.raises(ValueError, match="different choice"):
        replay(**dict(trial, visits=[replace(a, target=replace(a.target, evaluations=()))]))


async def test_withdrawal_preserves_only_the_valid_prefix(base, demo):
    args = await demo.inputs(base, "withdrawn")
    a, b = args["visits"]
    first = replay(**dict(args, at=a.known_at + timedelta(seconds=1)))
    final = replay(**args, previous=first)
    assert first.status == "active" and final.status == "superseded"
    assert final.visits == (a,) and final.history == (first.current,) and final.current is None
    assert b not in final.visits
    earlier = args["rows"][-1]
    changed = replace(earlier.outcome.assessment, known_at=a.request.at + timedelta(seconds=1))
    args["rows"][-1] = replace(earlier, outcome=replace(earlier.outcome, assessment=changed))
    assert not replay(**args).history
