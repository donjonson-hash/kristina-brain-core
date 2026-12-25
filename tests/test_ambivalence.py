"""A private pair can remain open without controlling an action or reading speech."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.affect_circuit import Risk, Stimulus
from kristina_brain.affect_contour import Step
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.ambivalence import Pair, Report
from kristina_brain.relationship_plasticity import compare

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
demo = run_path(str(EXAMPLES / "ambivalence.py"))
history = run_path(str(EXAMPLES / "relationship_plasticity.py"))
event, run, start, topic = (demo[k] for k in ("event", "run", "START", "TOPIC"))


def assessment(label, strength, **kw):
    return Assessment(label, strength, **{"experiencer": "a", "focus": "b", **kw})


def annotated(*parts, context=topic, name="measure", hour=0):
    episode = Episode("story", name, start + timedelta(hours=hour), parts)
    return Stimulus(Step(episode, 0), "a", "b", report=Report(context, episode))


def test_cancellation_is_not_indifference_and_silence_is_not_a_fresh_measurement():
    rows = demo["demo"]()["rows"]
    first, contact, no_contact, quiet, partial, again, update = rows
    assert first["anxiety"] == {"excitation": 0.04, "inhibition": 0.04, "delta": 0}
    assert first["feelings"]["now"] == [0.9, 0.9]
    assert [first[k]["overlap"] for k in ("feelings", "contact_distance", "share_privacy")] == [0.9, 0.65, 0.7]
    assert contact["observed_contact"] is True and contact["observed_private_choice"] == "withhold"
    assert no_contact["observed_contact"] is False and quiet["observed_contact"] is None
    for row in (contact, no_contact, quiet):
        assert row["feelings"]["status"] == "retained"
        assert row["feelings"]["overlap"] is None and row["feelings"]["last_complete_overlap"] == 0.9
        assert row["feelings"]["last_complete_event"] == "first"
    assert partial["feelings"]["status"] == "partial" and partial["feelings"]["overlap"] is None
    assert again["feelings"]["overlap"] == 0.6 and again["initiative_probe"] == "urgent_escalation_hold"
    assert again["feelings"]["opened_at"] == first["at"]
    assert update["feelings"]["overlap"] == 0 and update["feelings"]["opened_at"] is None
    assert update["contact_distance"]["last_complete_overlap"] == 0.2
    assert update["share_privacy"]["last_complete_overlap"] == 0.7


def test_contact_decision_and_disclosure_do_not_determine_the_private_vector():
    item = event("test", 0, warmth=0.9, wariness=0.7, contact=Pair(1, 1), disclosure=Pair(1, 1))
    (base,) = run([item])
    for contact in (False, True):
        decision = demo["observed_choice"]("test", contact)
        (frame,) = run([replace(item, step=replace(item.step, choice=decision))])
        assert frame.ambivalence == base.ambivalence
        assert frame.stimulus.step.choice.private.choice == "withhold"
        assert frame.ambivalence.share_privacy.current == Pair(1, 1)
    (no_report,) = run([replace(item, report=None)])
    assert no_report.ambivalence is None
    assert replace(base, stimulus=no_report.stimulus, ambivalence=None) == no_report
    (risk,) = run([replace(item, risk=Risk("distinct", 1))])
    assert risk.ambivalence == base.ambivalence and risk.with_stimulus.initiative.reason == "urgent_escalation_hold"
    with pytest.raises(FrozenInstanceError):
        base.ambivalence.share_privacy.current.first = 0


@pytest.mark.parametrize(
    "part",
    [
        assessment("warmth", 0.9, experiencer="other"),
        assessment("warmth", 0.9, focus=None),
        assessment("warmth", 0.9, focus="other"),
        assessment("warmth", 0.9, cause="different"),
        assessment("warmth", 0.9, confidence=0),
        assessment("warmth", None),
        assessment("positive", 1),
        assessment("joy", 1),
        assessment("concern", 1),
    ],
)
def test_wrong_attribution_missing_evidence_and_family_aliases_cannot_produce_a_pair(part):
    (frame,) = run([annotated(part, assessment("wariness", 0.5))])
    state = frame.ambivalence
    assert state.warmth_wariness.current == Pair(None, 0.5)
    assert state.warmth_wariness.current.overlap is None
    assert state.contact_distance.status == state.share_privacy.status == "unknown"


def test_same_clock_is_not_same_evidence_and_conflicting_revisions_have_no_winner():
    first = event("a", 0, warmth=0.8, contact=Pair(1, None))
    second = event("b", 0, wariness=0.9, contact=Pair(None, 1))
    last = event("c", 1)
    frames = run([second, last, first, second])
    assert frames == run([first, second, last])
    assert all(f.ambivalence.warmth_wariness.last_complete is None for f in frames)
    assert all(f.ambivalence.contact_distance.last_complete is None for f in frames)
    joint = event("d", 0, warmth=0.9, wariness=0.8)
    tie = run([first, joint, last])
    assert tie[0].ambivalence.warmth_wariness.last_complete is None
    assert tie[-1].ambivalence.warmth_wariness.last_complete.event_id == "d"
    with pytest.raises(ValueError, match="simultaneous"):
        run([joint, event("z", 0, warmth=0.2, wariness=0.3)])
    with pytest.raises(ValueError, match="conflicting event"):
        run([first, replace(first, report=replace(first.report, contact_distance=Pair(0, 1)))])
    with pytest.raises(ValueError, match="conflicting readings"):
        run([annotated(assessment("warmth", 0.5), assessment("warmth", 0.7))])


def test_new_evidence_can_reopen_only_its_own_channel():
    prev = event("a", 0, warmth=0.9, wariness=0.9, disclosure=Pair(0.7, 0.9))
    end = event("b", 1, warmth=0, wariness=0.7)
    begin = event("c", 2, warmth=0.4, wariness=0.6)
    later = event("d", 10000)
    frames = run([prev, end, begin, later])
    assert frames[0].ambivalence == run([prev])[0].ambivalence
    assert frames[1].ambivalence.warmth_wariness.status == "not_joint"
    assert frames[-1].ambivalence.warmth_wariness.last_complete.opened_at == begin.step.episode.at
    assert frames[-1].ambivalence.share_privacy.last_complete.opened_at == start
    for scope in (replace(topic, name="elsewhere"), replace(topic, cause="another")):
        isolated = replace(later, report=replace(later.report, topic=scope))
        assert run([prev, isolated])[-1].ambivalence.warmth_wariness.status == "unknown"
    with pytest.raises(ValueError):
        replace(prev, recipient="c")
    with pytest.raises(ValueError):
        replace(prev, report=end.report)


def test_equal_confident_levels_keep_both_poles_without_competing_for_a_budget():
    parts = (assessment("warmth", 1, confidence=0.8), assessment("wariness", 0.9), assessment("curiosity", 1))
    (first,) = run([annotated(*parts)])
    (reversed_parts,) = run([annotated(*reversed(parts))])
    assert first.ambivalence == reversed_parts.ambivalence
    assert first.ambivalence.warmth_wariness.current == Pair(0.8, 0.9)
    assert first.ambivalence.warmth_wariness.current.overlap == 0.8
    assert first.ambivalence.contact_distance.current.overlap is None
    assert Pair(1, 1).overlap == 1 and Pair(1, 0).overlap == 0 and Pair(1, None).overlap is None
    for invalid in (True, float("nan"), 1.1, -0.2):
        with pytest.raises(ValueError):
            Pair(0.3, invalid)


async def test_opposite_experience_traces_are_not_current_feelings(tmp_path):
    async with history["session"](tmp_path / "test.db") as (engine, clock):
        rows = [await history["add"](engine, clock, i, r) for i, r in enumerate((9, 1))]
        kwargs = await history["inputs"](engine, rows)
        live = history["signal"](paired=True)
        blank = replace(live.step.episode, parts=())
        idle = replace(live, step=Step(blank, 0), report=replace(live.report, episode=blank))
        quiet = await compare(engine, [idle], **kwargs)
        assert quiet.profile.traces.positive > 0 and quiet.profile.traces.negative > 0
        assert quiet.adjusted.ambivalence.warmth_wariness.status == "unknown"
        seen = await compare(engine, [live], **kwargs)
        assert seen.adjusted.ambivalence == seen.control.ambivalence == seen.signed_control.ambivalence
        assert seen.adjusted.ambivalence.warmth_wariness.current.overlap == 0.4
        assert seen.adjusted.axes["anxiety"] != seen.control.axes["anxiety"]
        wrong = kwargs["request"].model_copy(update={"goal": "another"})
        with pytest.raises(ValueError, match="another topic"):
            await compare(engine, [live], **{**kwargs, "request": wrong})
