"""Invariants of the isolated, multi-timescale circuit."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from kristina_brain.affect_circuit import AXES, Risk, Stimulus, replay
from kristina_brain.affect_contour import Step
from kristina_brain.affect_palette import PALETTE
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.memory_neurons import attend
from kristina_brain.modes import DEFAULT_MODE_DEFINITIONS

NOW = datetime(2026, 1, 1, tzinfo=UTC)
BASE = dict(
    energy=0.63, happiness=0.52, curiosity=0.59, anxiety=0.31, loneliness=0.30, creativity=0.58, irritation=0.13
)
ARGS = dict(scope="pair", observer="self", recipient="peer", start=NOW, initial=BASE, baseline=BASE)


def sample(index, *parts, seconds=0, risk=None):
    event = Episode("pair", f"e{index:05}", NOW + timedelta(seconds=seconds), parts)
    return Stimulus(Step(event, 0), "self", "peer", risk)


def feeling(name, value=1.0, **kw):
    return Assessment(name, value, "self", **kw)


def test_complete_palette_and_no_family_collapse():
    assert len(PALETTE) == 30
    frames = replay([sample(i, feeling(name)) for i, name in enumerate(PALETTE)], **ARGS)
    for name, frame in zip(PALETTE, frames, strict=True):
        assert {p.source for p in frame.packets} == {name}
        assert set(frame.axes) == set(AXES)
        assert all(0 <= axis.after <= 1 for axis in frame.axes.values())
        assert not frame.cells["risk"].incoming
    joy, warmth = [replay([sample(0, feeling(n))], **ARGS)[0] for n in ("joy", "warmth")]
    assert joy.axes["energy"].applied > 0 == warmth.axes["energy"].applied


@pytest.mark.parametrize(
    ("axis", "edge", "push", "reverse"),
    [
        ("curiosity", 1.0, "curiosity", "fear"),
        ("anxiety", 1.0, "concern", "relief"),
        ("happiness", 0.0, "frustration", "joy"),
        ("loneliness", 0.0, "warmth", "sadness"),
        ("withdrawal_147", 1.0, "frustration", "warmth"),
        ("crisis_957", 0.0, "relief", "shock"),
    ],
)
def test_saturated_trace_is_counted_and_reversal_is_immediate(axis, edge, push, reverse):
    modes = {k: spec.baseline for k, spec in DEFAULT_MODE_DEFINITIONS.items()}
    initial = dict(BASE)
    (initial if axis in BASE else modes)[axis] = edge
    seq = [sample(i, feeling(push)) for i in range(80)]
    frames = replay([*seq, sample(80, feeling(reverse))], **{**ARGS, "initial": initial}, initial_modes=modes)
    last = frames[-2].axes[axis]
    assert last.after == edge and last.applied == 0 and last.residual != 0
    assert last.trace_up + last.trace_down == pytest.approx(80 * abs(last.residual))
    assert frames[-1].axes[axis].after != edge


def test_repetitions_and_floating_point_roundoff_leave_evidence():
    frames = replay([sample(i, feeling("curiosity", 0.8)) for i in range(200)], **ARGS)
    assert frames[5].axes["curiosity"].after == pytest.approx(0.918)
    assert all(f.axes["curiosity"].applied > 0 for f in frames[:12])
    a, b = (f.axes["curiosity"] for f in frames[-2:])
    assert a.after == b.after and b.trace_up > a.trace_up and b.residual > 0
    assert frames[-1].cells["exploration"].potential > frames[-2].cells["exploration"].potential


def test_competing_currents_survive_cancellation_and_part_order():
    parts = (feeling("warmth"), feeling("frustration"))
    a, b = [replay([sample(0, *order)], **ARGS)[0] for order in (parts, parts[::-1])]
    assert a.axes == b.axes and a.cells == b.cells
    axis = a.axes["anxiety"]
    assert axis.after == axis.before and axis.positive == axis.negative == 0.04
    assert axis.trace_up == axis.trace_down == 0.04


def test_identity_uncertainty_and_zero_are_not_neutral():
    seq = [
        sample(
            0,
            feeling("unknown"),
            feeling(None),
            feeling("fear", 0.3, confidence=0),
            feeling("anger", 0),
            feeling("joy", None),
            feeling("concern", focus="third"),
            Assessment("anger", 0.9, "peer"),
        )
    ]
    missing = replay(seq, **ARGS)[0]
    assert not missing.packets and missing.with_stimulus == missing.without_stimulus
    neutral = replay([sample(1, feeling("neutral"))], **ARGS)[0]
    assert neutral.packets
    weak = replay([sample(2, feeling("joy", 0.25, confidence=0.2))], **ARGS)[0]
    assert weak.axes["happiness"].positive == pytest.approx(0.008)


def test_equal_amplitude_different_target_cannot_recreate_urgency():
    def probe(name, **kw):
        return replay([sample(1, feeling(name, 0.9, **kw))], **ARGS)[0]

    direct = probe("frustration", aimed_at_self=True)
    concern = probe("concern", focus="peer")
    other = probe("frustration", aimed_at_self=False, focus="peer")
    assert concern.cells == other.cells and concern.axes == other.axes
    assert direct.cells["defense"].incoming == concern.cells["care"].incoming == 0.9
    assert concern.cells["defense"].incoming == direct.cells["care"].incoming == 0
    assert concern.axes["crisis_957"].applied == 0
    assert probe("concern").cells["uncertainty"].incoming == 0.9
    assert probe("frustration").cells["defense"].incoming == 0
    assert all(f.with_stimulus.initiative.reason != "urgent_escalation_hold" for f in (direct, concern))


def test_danger_and_concern_are_independent_across_a_pause():
    a = sample(0, feeling("frustration", 0.9, aimed_at_self=True), risk=Risk("evidence", 0.9))
    b = sample(1, feeling("concern", 0.7, focus="peer"), seconds=1920)
    first, second = replay([a, b], **ARGS)
    assert first.with_stimulus.initiative.reason == "urgent_escalation_hold"
    assert second.cells["care"].incoming == 0.7 and second.cells["defense"].before > 0
    assert not second.cells["risk"].incoming and not second.cells["defense"].incoming
    assert second.with_stimulus.initiative.reason != "urgent_escalation_hold"
    concurrent = replay([replace(b, risk=Risk("independent", 0.8))], **ARGS)[0]
    assert concurrent.cells["care"].incoming == 0.7
    assert concurrent.with_stimulus.initiative.reason == "urgent_escalation_hold"
    assert concurrent.without_stimulus.initiative.reason != "urgent_escalation_hold"
    assert concurrent.without_stimulus.scores["ask"] < concurrent.with_stimulus.scores["ask"]


def test_replay_is_idempotent_isolated_and_cadence_independent():
    a = sample(0, feeling("joy", focus="peer"))
    b = sample(1, seconds=900)
    c = sample(2, seconds=3600)
    history = replay([c, a, a], **ARGS)
    assert len(history) == 2 and history == replay([a, c], **ARGS)
    end = replay([a, b, c], **ARGS)[-1]
    for key, axis in history[-1].axes.items():
        assert end.axes[key].after == pytest.approx(axis.after)
        assert end.axes[key].trace_up == pytest.approx(axis.trace_up)
    assert end.cells["affiliation"].potential == pytest.approx(0.5)
    assert end.without_stimulus == end.with_stimulus
    for bad in (
        replace(a, risk=Risk("new", 0.1)),
        replace(a, recipient="stranger"),
        replace(a, observer="other"),
        sample(9, seconds=-1),
        replace(a, step=Step(replace(a.step.episode, scope="wrong"), 0)),
    ):
        with pytest.raises(ValueError):
            replay([a, bad], **ARGS)
    with pytest.raises(ValueError):
        Risk("", 1)
    with pytest.raises(ValueError):
        Risk("ref", float("nan"))


def test_attention_reads_field_but_does_not_change_records():
    rows = [
        dict(
            event_id=str(i),
            episode_id=str(i),
            zone="episode",
            facts=[],
            revision=1,
            cues=["lamp", "steps"] if i == 0 else ["lamp"],
        )
        for i in range(7)
    ]
    seen = []
    for load in (0.15, 0.95):
        modes = {k: spec.baseline for k, spec in DEFAULT_MODE_DEFINITIONS.items()}
        modes["social_overload"] = load
        frame = replay([sample(0)], **ARGS, initial_modes=modes)[0]
        working, _ = attend(
            rows,
            query={"steps"},
            evidence=set(),
            episode_id=None,
            verdict=None,
            limit=7,
            now=NOW,
            automatic=True,
            chem=frame.field,
        )
        seen.append(len(working))
        assert working[0]["reason"] == "direct" and all("reason" not in row for row in rows)
    assert seen == [7, 1]


def test_same_risk_basis_cannot_be_recounted_and_joy_has_no_implied_addressee():
    first = sample(1, risk=Risk("one", 0.4))
    with pytest.raises(ValueError, match="risk evidence"):
        replay([first, sample(2, risk=Risk("one", 0.4))], **ARGS)
    assert replay([first, first], **ARGS)[0].cells["risk"].potential == 0.4
    for focus in (None, "self"):
        assert replay([sample(1, feeling("joy", focus=focus))], **ARGS)[0].cells["affiliation"].incoming == 0


def test_subthreshold_pulses_sum_with_leak_and_keep_overshoot_even_at_ceiling():
    args = {**ARGS, "initial": {**BASE, "curiosity": 1.0}}
    a = sample(0, feeling("curiosity", 0.8))
    b = sample(1, feeling("curiosity", 0.7), seconds=1800)
    c = sample(2, feeling("curiosity", 0.7), seconds=3600)
    _, frame = replay([a, b], **args)
    cell = frame.receptors["curiosity"]
    assert cell.fired and cell.charge == pytest.approx(0.1)
    assert not frame.receptors["interest"].fired
    assert not replay([a, c], **args)[-1].receptors["curiosity"].fired
    saturated = replay([a, replace(b, step=Step(replace(b.step.episode, at=NOW), 0))], **args)[-1]
    assert saturated.axes["curiosity"].applied == 0 and saturated.receptors["curiosity"].fired


def test_receptor_wakes_only_earlier_evidence_of_its_own_label():
    events = [
        sample(0, feeling("interest", 0.8)),
        sample(1, feeling("curiosity", 0.8), seconds=1),
        sample(2, feeling("curiosity", 0.8), seconds=2),
        sample(3, seconds=3),
    ]
    frames = replay(events, **ARGS)
    assert [f.recalled for f in frames] == [(), (), ("e00001",), ()]
    assert frames[-1].packets == () and frames[-1].with_stimulus == frames[-1].without_stimulus
    assert frames[2].axes["curiosity"].positive == pytest.approx(0.128)


def test_six_pulse_budget_for_every_curve_and_two_personal_baselines():
    for base in (BASE, {name: 1 - x for name, x in BASE.items()}):
        for name in PALETTE:
            seq = [sample(i, feeling(name, 0.8)) for i in range(6)]
            start, *_, end = replay(seq, **{**ARGS, "initial": base, "baseline": base})
            for key in AXES:
                x, y = start.axes[key].before, end.axes[key].after
                assert 0.2 * x - 1e-12 <= y <= 1 - 0.2 * (1 - x) + 1e-12
                assert abs(end.axes[key].applied) <= abs(start.axes[key].applied) + 1e-12
