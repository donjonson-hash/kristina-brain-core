"""A core choice identifies an alternative, but cannot establish its later intensity."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.ambivalence import Pair
from kristina_brain.cognitive_autonomy import Probe, Receipt, Refusal
from kristina_brain.motive_aftereffect import Trace, review

HOUR = timedelta(hours=1)


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_aftereffect

    return motive_aftereffect


@pytest.fixture
async def cases(demo):
    return await demo.cases()


def test_same_reports_follow_the_actual_core_choice_including_no_decision(demo, cases):
    speak, pause, unresolved = cases
    assert speak.before.report == pause.before.report == unresolved.before.report
    assert speak.decision.public.meaning.commitments == {"plan_route"}
    assert speak.decision.intent.choice == "speak" and (speak.side, speak.initial) == ("distance", 0.65)
    assert pause.decision.intent.choice == "pause" and (pause.side, pause.initial) == ("contact", 0.85)
    assert unresolved.decision.intent.choice is unresolved.side is unresolved.initial is None
    assert unresolved.origin == "no_decision"
    for trace, expected in zip(cases, (0.55, 0.72, None), strict=True):
        now = trace.decision.experience.view.at + HOUR
        view = review(trace, demo.measurements(trace), at=now)
        if expected is None:
            assert view.timeline == () and view.current is None
        else:
            assert view.current.value == expected and view.current.status == "observed_again"
            assert len(view.timeline) == 1
        assert trace.decision.experience.acceptance.value is False


def test_transport_and_private_expression_cannot_rewrite_the_trace(demo, cases):
    speak, pause, _ = cases
    scene = demo.scene
    data = demo.measurements(speak)
    now = data[0].known_at
    before = review(speak, data, at=now)
    probe = Probe(speak.decision)

    def attempt(fn):
        return probe.attempt(generator="fixture", render=fn, assess=scene.annotate)

    assert attempt(lambda _: Refusal.REFUSED).status == "refused"
    assert attempt(scene.render_line(scene.WRITE)).status == "distorted"
    assert attempt(scene.render_line(scene.WARM)).status == "distorted"
    for delivered in (False, True):
        pending = attempt(scene.render_line(scene.ROUTE))
        assert pending.status == "pending" and not probe.said
        receipt = Receipt(ticket=pending.ticket, receipt_id=f"receipt-{int(delivered)}", delivered=delivered)
        assert probe.record(receipt).status == ("delivered" if delivered else "undelivered")
        assert len(probe.said) == int(delivered)
        assert review(speak, data, at=now) == before
    assert pause.decision.public is None and speak.decision.public.meaning.disclosed == frozenset()
    assert "contact_distance" not in speak.decision.public.model_dump_json()
    with pytest.raises(FrozenInstanceError):
        speak.before.report.contact_distance.second = 0


def test_a_gap_is_unknown_explicit_zero_and_later_return_remain_separate(demo, cases):
    speak = cases[0]
    rows = demo.measurements(speak)
    t = speak.decision.experience.view.at
    gap = review(speak, rows, at=t + 2 * HOUR)
    assert gap.current is None and gap.last_measured.value == 0.55 and gap.timeline[-1].status == "unknown"
    later = review(speak, reversed(rows + rows), at=t + 30 * 24 * HOUR)
    assert later.current is None and later.last_measured.value == 0.45
    assert later.timeline[:2] == gap.timeline
    assert [p.status for p in later.timeline] == ["observed_again", "unknown", "observed_again", "zero", "returned"]
    assert later.timeline[2].change_from_origin == pytest.approx(0.15)
    assert later.timeline[3].value == 0 and later.timeline[3].change_from_origin == -0.65
    assert later.trace.initial == 0.65
    assert review(speak, rows, at=t + 4 * HOUR).current.value == 0
    assert review(speak, (), at=t + 30 * 24 * HOUR).last_measured is None


def test_late_report_can_revise_chronology_only_when_known(demo, cases):
    trace = cases[0]
    time = trace.decision.experience.view.at
    zero = replace(demo.sample(trace, "zero", 1, distance=0), known_at=time + 3 * HOUR)
    later = demo.sample(trace, "later", 2, distance=0.6)
    early = review(trace, [zero, later], at=time + 2 * HOUR)
    assert early.current.status == "observed_again"
    revised = review(trace, [later, zero], at=time + 3 * HOUR)
    assert revised.current is None and revised.last_measured.status == "returned"
    assert revised.last_measured.reading == later and len(early.timeline) == 1


def test_no_retroactive_motive_from_a_new_report(demo, cases):
    original = cases[0]
    for amount, status in ((0, "absent"), (None, "unmeasured")):
        report = replace(original.before.report, contact_distance=Pair(0.9, amount))
        trace = Trace(original.decision, replace(original.before, report=report))
        row = demo.sample(trace, "new", 1, distance=1)
        assert trace.origin == status and trace.initial == amount
        assert review(trace, [row], at=row.known_at).timeline == ()


def test_origin_requires_the_exact_pre_choice_observation(cases):
    trace, pause, _ = cases
    first = trace.before
    t = trace.decision.experience.view.at
    event = first.report.episode
    bad_reports = [
        replace(first.report, episode=replace(event, at=event.at + timedelta(seconds=1))),
        replace(first.report, episode=replace(event, event_id="different")),
        replace(first.report, topic=replace(first.report.topic, name="different")),
    ]
    for row in (pause.before, replace(first, synthetic=False), replace(first, known_at=t),
                *(replace(first, report=item) for item in bad_reports)):
        with pytest.raises(ValueError):
            Trace(trace.decision, row)
    with pytest.raises(ValueError):
        replace(first, known_at=event.at - HOUR)
    with pytest.raises(ValueError):
        review(trace, [], at=t - HOUR)


def test_recipient_versions_context_and_chronology_cannot_cross(demo, cases):
    trace = cases[0]
    row = demo.sample(trace, "later", 1, distance=1)
    topic = row.report.topic
    for name in ("scope", "speaker", "recipient"):
        with pytest.raises(ValueError, match="relationship"):
            replace(row, key=row.key.model_copy(update={name: "other"}))
    invalid = [
        replace(row, key=row.key.model_copy(update={k: v}))
        for k, v in (("source_id", "other"), ("event_id", "other"), ("source_revision", 2),
                     ("emotional_version", 2), ("decision_version", 2))
    ]
    for other in (replace(topic, name="different"), replace(topic, cause="different")):
        invalid.append(replace(row, report=replace(row.report, topic=other)))
    invalid.extend([replace(row, synthetic=False), demo.sample(trace, "same", 0), demo.sample(trace, "bye", 1)])
    for other in invalid:
        with pytest.raises(ValueError, match="distinct later"):
            review(trace, [other], at=row.known_at)


def test_same_instant_has_no_invented_order_and_duplicates_do_not_amplify(demo, cases):
    trace = cases[0]
    zero = demo.sample(trace, "zero", 1, distance=0)
    a = demo.sample(trace, "a", 2, distance=0.7)
    b = demo.sample(trace, "b", 2, distance=0.7)
    unknown = demo.sample(trace, "z", 2, contact=1)
    check = review(trace, [b, a, unknown, zero, a], at=a.known_at)
    assert check == review(trace, [zero, a, b, unknown], at=a.known_at)
    assert [p.status for p in check.timeline] == ["zero", "returned", "returned", "unknown"]
    assert check.current.value == 0.7
    with pytest.raises(ValueError, match="simultaneous"):
        review(trace, [a, demo.sample(trace, "new", 2, distance=0)], at=a.known_at)
    with pytest.raises(ValueError, match="conflicting"):
        review(trace, [a, demo.sample(trace, "a", 2, distance=0)], at=a.known_at)
