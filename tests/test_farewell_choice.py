"""Counterfactual controls on one synthetic Chris/Alex observation."""
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.cognitive_autonomy import Probe, Refusal
from kristina_brain.farewell_choice import form

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "chris_farewell.py"))
history, decide, observation = DEMO["history"], DEMO["decide"], DEMO["observation"]


def forbidden(_):
    pytest.fail("no rendering or assessment was authorized")


async def test_only_prior_self_appraisals_switch_the_public_meaning_before_rendering():
    fact, view = await observation()
    one = decide(fact, view, history())
    two = decide(fact, view, history(swap=True))
    assert one.wish == "plan_route" and two.wish == "write_first"
    assert one.evidence_ids == two.evidence_ids
    assert [(s.impulse, s.forecast) for s in one.scores] == [(s.impulse, s.forecast) for s in two.scores]
    for result, accepted, rejected in ((one, "ROUTE", "WRITE"), (two, "WRITE", "ROUTE")):
        assert result.decision.public.meaning.commitments == {result.wish}
        probe = Probe(result.decision)
        for line, expected in ((accepted, "pending"), (rejected, "distorted")):
            outcome = probe.attempt(generator="fixture", render=DEMO["render_line"](DEMO[line]), assess=DEMO["annotate"])
            assert outcome.status == expected
        assert not probe.said


async def test_promise_history_changes_the_pledge_but_preserves_the_private_wish():
    fact, view = await observation()
    baseline = decide(fact, view, history())
    for kept, reason in ((False, "risk"), (None, "unrated")):
        result = decide(fact, view, history(fulfilled=kept))
        assert result.reason == reason and result.wish == baseline.wish == "plan_route"
        assert [s.strength for s in result.scores] == [s.strength for s in baseline.scores]
        assert result.decision.public is None and result.decision.intent.choice is None
        assert result.decision.intent.feelings == {"warmth"}
        assert Probe(result.decision).attempt(generator="unused", render=forbidden, assess=forbidden).status == "no_decision"


async def test_no_promise_at_break_even_or_without_a_burden_rating():
    # Three fulfilled promises in four trials give q = 2/3. At burden 10 the net value is zero.
    rows = [replace(r, kept_promise=False) if r.event.event_id == "past-4" else r for r in history()]
    cases = []
    for burden in (0, 10, None):
        fact, view = await observation(burden=burden, accepted=True)
        cases.append(decide(fact, view, rows))
    assert [item.reason for item in cases] == ["chosen", "risk", "unrated"]
    assert all(item.wish == "plan_route" and not item.decision.intent.allowed for item in cases)
    assert cases[1].promise_value == pytest.approx(0)


async def test_overload_can_choose_pause_while_weak_evidence_is_not_a_pause():
    fact, view = await observation()
    overload = dict(DEMO["BASE"], energy=0.1, irritation=1.0, anxiety=1.0)
    pause = decide(fact, view, history(), state=overload)
    assert pause.wish == pause.decision.intent.choice == "pause"
    assert Probe(pause.decision).attempt(generator="unused", render=forbidden, assess=forbidden).status == "pause"
    weak = decide(fact, view, ())
    assert weak.wish is None and weak.reason == "weak" and weak.decision.intent.choice is None


async def test_ordinary_farewell_and_exact_tie_are_independent_of_order():
    fact, view = await observation()
    earlier = [replace(r, would_repeat=r.aim == "farewell") for r in history()]
    bye = decide(fact, view, earlier)
    assert bye.wish == "farewell" and bye.decision.public.meaning.commitments == set()
    tied = [replace(r, would_repeat=True) if r.aim == "write_first" else r for r in earlier]
    result = decide(fact, view, tied)
    assert result == decide(fact, view, reversed(tied))
    assert result.reason == "ambiguous" and result.wish is None and result.decision.public is None


async def test_current_episode_late_information_and_duplicates_cannot_teach_the_choice():
    fact, view = await observation()
    rows = history()
    first = rows[0]
    baseline = decide(fact, view, rows)
    late = replace(first, known_at=view.view.at, would_repeat=not first.would_repeat)
    assert decide(fact, view, [*rows, *rows, late]) == baseline
    for invalid in (replace(first, observer="other"), replace(first, recipient="other"), replace(first, synthetic=False),
                    replace(first, event=replace(first.event, scope="other")),
                    replace(first, event=replace(first.event, event_id=fact.source.event_id)),
                    replace(first, would_repeat=not first.would_repeat),
                    replace(first, event=replace(first.event, at=fact.source.occurred_at), known_at=fact.source.occurred_at)):
        with pytest.raises(ValueError):
            decide(fact, view, [*rows, invalid])


async def test_another_frame_or_source_revision_cannot_supply_the_impulse():
    fact, view = await observation()
    frame = DEMO["affect"](DEMO["BASE"])
    wrong = replace(frame.step.episode, at=frame.step.episode.at - timedelta(seconds=1))
    for item in (replace(frame, binding=None), replace(frame, binding=replace(frame.binding, observer="other")),
                 replace(frame, step=replace(frame.step, episode=wrong))):
        with pytest.raises(ValueError):
            form(fact, view, item, history=history(), version=1, feelings=frozenset())
    with pytest.raises(ValueError):
        decide(fact, replace(view, source_revision=fact.revision + 1), history())


async def test_failed_expression_is_not_learning_and_private_information_stays_private():
    fact, view = await observation()
    result = decide(fact, view, history())
    probe = Probe(result.decision)

    def refuse(public):
        assert set(public.model_dump()) == {"speaker", "recipient", "meaning"}
        assert not public.meaning.disclosed
        return Refusal.REFUSED

    assert probe.attempt(generator="fixture", render=refuse, assess=forbidden).status == "refused"
    ticket = probe.attempt(generator="fixture", render=DEMO["render_line"](DEMO["ROUTE"]), assess=DEMO["annotate"]).ticket
    assert ticket is not None and not probe.said
    assert result == decide(fact, view, history())
    assert result.wish == "plan_route" and result.decision.intent.feelings == {"warmth"}
