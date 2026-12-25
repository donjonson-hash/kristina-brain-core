"""Separate an encounter's personal meaning from its affect, cost and future social choices."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.motive_past_meaning import reassess
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_past_meaning

    return motive_past_meaning


@pytest.fixture
async def base(demo):
    return await demo.motive_attribution.setup()


@pytest.fixture
async def trial(base, demo):
    return await demo.inputs(base, "less")


@pytest.mark.parametrize("side", ["distance", "contact"])
async def test_same_affect_different_meaning_no_change_to_fact_or_future(demo, side):
    base = await demo.motive_attribution.setup(side)
    same, less, neutral, negative, missing = [
        reassess(**await demo.inputs(base, name)) for name in ("retain", "less", "balance", "reverse", "unknown")
    ]
    assert all(r.experience == same.experience and r.initial == same.initial
               for r in (less, neutral, negative, missing))
    assert same.initial.value == pytest.approx(0.8) and same.delta == 0
    assert less.delta == pytest.approx(-0.4) and less.current.sign == "positive"
    assert neutral.current.value == 0 and neutral.current.sign == "balanced"
    assert negative.current.value == pytest.approx(-0.2) and negative.current.sign == "negative"
    assert missing.status == "incomplete" and missing.current is missing.delta is None
    assert missing.revisions[-1].sign == "unknown"
    action = base[1][0].outcome.enacted
    decision = action.decision
    assert negative.experience.original.key == decision.key and negative.experience.original.tone == 1
    assert decision.experience.view.burden == 8 and decision.experience.acceptance is None
    assert not decision.intent.allowed and action.action == negative.current.perspective.action
    assert all(p.future is p.limit is None for p in negative.current.perspective.priorities)
    if side == "distance":
        assert decision.intent.choice == "pause" and decision.public is None
    else:
        assert decision.public.meaning.content == {"farewell"} and not decision.public.meaning.commitments


async def test_affect_control_learned_preferences_and_correct_event(demo, base, trial):
    reference = reassess(**trial)
    altered = reassess(**await demo.inputs(base, "different_state"))
    assert reference.experience.current.after != altered.experience.current.after
    assert reference.current.value == altered.current.value
    priorities = reassess(**await demo.inputs(base, "priorities"))
    assert priorities.experience == reference.experience
    assert priorities.current.value == pytest.approx(-0.1)
    second = reassess(**await demo.inputs(base, "second"))
    assert second.current.perspective.action == base[1][1].outcome.enacted.action
    assert second.experience.original.tone == -1 and second.current.sign == "positive"


async def test_revisable_history_checkpoint_and_idempotence(demo, base):
    args = await demo.inputs(base, "sequence")
    first, second, third = args["readings"]
    prefix = reassess(**dict(args, at=second.known_at))
    assert len(prefix.revisions) == 1 and prefix.revisions[0].value == pytest.approx(0.4)
    assert prefix.status == "pending" and prefix.current is None
    result = reassess(**args, previous=prefix)
    assert [m.value for m in result.revisions] == pytest.approx([0.4, -0.2, 0.8])
    assert [m.perspective.version for m in result.revisions] == [2, 3, 4]
    assert result.delta == 0 and result.revisions[0] == prefix.revisions[0]
    repeated = {k: reversed(v + v) if k in ("ticks", "visits", "rows", "impressions", "preferences",
                                            "readings", "comparisons") else v for k, v in args.items()}
    assert reassess(**repeated) == result
    with pytest.raises(ValueError, match="rewrite"):
        reassess(**dict(args, readings=[replace(first, closeness=0), second, third]), previous=prefix)
    with pytest.raises(ValueError, match="rewrite"):
        reassess(**dict(args, readings=[]), previous=prefix)
    with pytest.raises(ValueError, match="reused"):
        reassess(**dict(args, readings=[first, replace(second, basis=first.basis), third]))


def test_first_free_tick_only_and_strict_knowledge_boundary(trial):
    reading, = trial["readings"]
    *earlier, tick = trial["ticks"]
    assert reassess(**dict(trial, at=tick.at)).status == "pending"
    delayed = replace(reading, known_at=tick.at)
    assert reassess(**dict(trial, readings=[delayed])).status == "incomplete"
    for trigger in ("prompt", "cue", None):
        ticks = [*earlier, Tick(tick.at, trigger), Tick(tick.at + timedelta(minutes=1), "free")]
        record = reassess(**dict(trial, ticks=ticks))
        assert record.status == ("unknown_trigger" if trigger is None else "prompted")
        assert not record.revisions and record.current is None
    with pytest.raises(ValueError, match="earlier response"):
        replace(reading, at=reading.response.visit.known_at)


async def test_no_active_reading_on_failure_or_withdrawal_and_no_reusing_access_tick(demo, base):
    failed = reassess(**await demo.inputs(base, "unavailable"))
    assert failed.status == "no_response" and not failed.revisions
    withdrawn = await demo.inputs(base, "withdrawn")
    after = reassess(**withdrawn)
    assert after.status == "superseded" and after.current is None and len(after.revisions) == 1
    ticks = withdrawn["ticks"]
    later = Tick(ticks[-1].at + timedelta(minutes=1), "free")
    before = reassess(**dict(withdrawn, ticks=[*ticks[:-1], later]))
    assert before.status == "superseded" and not before.revisions
    seq = await demo.inputs(base, "sequence")
    requests = [v.request for v in seq["visits"]]
    result = reassess(**dict(seq, ticks=[t for t in seq["ticks"] if t.at < requests[0].at or t in requests]))
    assert result.status == "pending" and not result.revisions


def test_no_weights_from_foreign_late_or_coerced_choices(trial):
    comparison, = trial["comparisons"]
    late = replace(comparison, known_at=trial["impressions"][0].feelings.episode.at)
    coerced = replace(comparison, tradeoff=replace(comparison.tradeoff, free_choice=False))
    for rows in ([], [late], [coerced]):
        result = reassess(**dict(trial, comparisons=rows))
        assert result.status == "incomplete" and result.current is None
    pair = comparison.tradeoff
    wrong = replace(comparison, tradeoff=replace(pair, act=replace(pair.act, recipient="another")))
    with pytest.raises(ValueError, match="independent"):
        reassess(**dict(trial, comparisons=[wrong]))


def test_rejects_unsupported_or_substituted_readings(trial):
    reading, = trial["readings"]
    for patch in (dict(author="alex"), dict(closeness=True), dict(self_direction=float("nan")),
                  dict(key=reading.key.model_copy(update={"decision_version":2}))):
        with pytest.raises(ValueError):
            replace(reading, **patch)
    for basis in (trial["initial"].basis, trial["visits"][0].receipt, trial["estimate"].basis,
                  trial["comparisons"][0].basis, trial["outlook"].basis):
        with pytest.raises(ValueError, match="reused"):
            reassess(**dict(trial, readings=[replace(reading, basis=basis)]))
    with pytest.raises(ValueError, match="conflicting"):
        reassess(**dict(trial, readings=[reading, replace(reading, self_direction=0)]))
    with pytest.raises(ValueError, match="unverified"):
        reassess(**dict(trial, readings=[replace(reading, response=replace(reading.response, version=2))]))
    initial = trial["initial"]
    with pytest.raises(ValueError, match="before the question"):
        reassess(**dict(trial, initial=replace(initial, known_at=trial["question"].opened_at)))
